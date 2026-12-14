
"""Detect screw heads using OpenCV and the STL's four-hole pattern."""

import argparse
import math
from pathlib import Path

import cv2
import numpy as np

from detect_screw_heads import detect_screws


# Four hole centers measured from foundryFastenPart.stl.
# Coordinates are relative to the center of the hole pattern.
STL_CENTERS_XY = np.array([
    [-21.2135,  21.2136],  # Upper-left
    [ 21.2130,  21.2136],  # Upper-right
    [-21.2135, -21.2128],  # Lower-left
    [ 21.2130, -21.2128],  # Lower-right
], dtype=np.float64)

LABELS = ("UL", "UR", "LL", "LR")


def edge_support(edges, x, y, radius, samples=90):
    """Check how much of a proposed circle follows actual image edges."""

    height, width = edges.shape
    count = 0

    for theta in np.linspace(
        0, 2 * np.pi, samples, endpoint=False
    ):
        px = round(x + radius * np.cos(theta))
        py = round(y + radius * np.sin(theta))

        if px < 2 or py < 2:
            continue

        if px + 2 >= width or py + 2 >= height:
            continue

        neighborhood = edges[
            py - 2:py + 3,
            px - 2:px + 3
        ]

        if np.any(neighborhood > 0):
            count += 1

    return count / samples


def refine_at_prediction(image, predicted, expected_radius):
    """Search for a screw top near the STL-predicted position."""

    height, width = image.shape[:2]
    scale = min(width / 1920.0, height / 1200.0)

    cx, cy = predicted
    half = max(25, round(57 * scale))

    x0 = max(0, round(cx) - half)
    y0 = max(0, round(cy) - half)
    x1 = min(width, round(cx) + half)
    y1 = min(height, round(cy) + half)

    # Prepare the image for edge-based circle detection.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    contrast = clahe.apply(gray)
    blurred = cv2.GaussianBlur(contrast, (5, 5), 0)
    edges = cv2.Canny(blurred, 60, 130)

    roi = blurred[y0:y1, x0:x1]

    if roi.size == 0 or min(roi.shape[:2]) < 20:
        return None

    # Find potential circular screw-head boundaries.
    circles = cv2.HoughCircles(
        roi,
        cv2.HOUGH_GRADIENT,
        dp=1.0,
        minDist=max(12, round(22 * scale)),
        param1=110,
        param2=14,
        minRadius=max(4, round(16 * scale)),
        maxRadius=max(8, round(45 * scale))
    )

    if circles is None:
        return None

    candidates = []

    for local_x, local_y, radius in circles[0]:
        x = float(x0 + local_x)
        y = float(y0 + local_y)
        radius = float(radius)

        distance = math.hypot(x - cx, y - cy)

        # Reject circles far from the predicted screw position.
        if distance > 33 * scale:
            continue

        support = edge_support(
            edges, x, y, radius
        )

        radius_error = abs(radius - expected_radius)

        # Favor strong circular edges near the predicted location.
        score = (
            100 * support
            - 1.3 * distance / scale
            - 0.45 * radius_error / scale
        )

        candidates.append(
            (score, x, y, radius, support)
        )

    if not candidates:
        return None

    best = max(candidates, key=lambda item: item[0])

    score, x, y, radius, support = best

    # A weak edge is not enough to confirm a screw.
    if support < 0.45:
        return None

    return x, y, radius, support


def model_guided_detect(image):
    """Use three baseline detections and the STL pattern to check the fourth."""

    # Start with the detector we already developed.
    baseline, _, _ = detect_screws(image)

    debug = image.copy()
    height, width = image.shape[:2]
    scale = min(width / 1920.0, height / 1200.0)

    # We need all four initial candidates to identify their positions.
    if len(baseline) != 4:
        cv2.putText(
            debug,
            "BASELINE INCOMPLETE - NO MODEL FIX",
            (35, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            3
        )

        print(
            f"Baseline detected {len(baseline)}/4 candidates."
        )

        return [], debug

    # Extract screw centers from the baseline detector.
    points = np.array(
        [[d[0], d[1]] for d in baseline],
        dtype=np.float64
    )

    # The fourth value from our baseline is edge support.
    supports = np.array(
        [d[3] for d in baseline],
        dtype=np.float64
    )

    # For now, assume the weakest edge-supported detection
    # is the one that needs refinement.
    weak_index = int(np.argmin(supports))

    known_indices = [
        i for i in range(4)
        if i != weak_index
    ]

    # Fit an affine transform between the STL hole pattern
    # and the three image-space detections.
    model_points = np.column_stack([
        STL_CENTERS_XY[known_indices],
        np.ones(3)
    ])

    image_points = points[known_indices]

    try:
        coefficients = np.linalg.solve(
            model_points, image_points
        )
    except np.linalg.LinAlgError:
        print("Could not fit STL geometry.")
        return [], debug

    # Predict the missing screw position.
    model_position = np.append(
        STL_CENTERS_XY[weak_index], 1.0
    )

    predicted = model_position @ coefficients

    # Reject cases with nearly overlapping reference points.
    edge_a = np.linalg.norm(
        points[known_indices[0]]
        - points[known_indices[1]]
    )

    edge_b = np.linalg.norm(
        points[known_indices[0]]
        - points[known_indices[2]]
    )

    if min(edge_a, edge_b) < 30 * scale:
        print("Reference detections are too close together.")
        return [], debug

    # Use the other screw sizes as a reference.
    expected_radius = float(np.median([
        baseline[i][2]
        for i in known_indices
    ]))

    # Look for the actual screw boundary at the predicted location.
    refined = refine_at_prediction(
        image,
        predicted,
        expected_radius
    )

    results = list(baseline)

    if refined is None:
        results[weak_index] = None
    else:
        results[weak_index] = refined

    # Draw all accepted screw candidates.
    for i, detection in enumerate(results):
        if detection is None:
            continue

        u, v, radius, support = detection

        center = (round(u), round(v))

        cv2.circle(
            debug,
            center,
            round(radius),
            (0, 255, 0),
            2
        )

        cv2.circle(
            debug,
            center,
            4,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            debug,
            f"{LABELS[i]} ({u:.0f}, {v:.0f})",
            (center[0] + 10, center[1] - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

    # Purple cross marks the position predicted by the STL.
    predicted_center = (
        round(predicted[0]),
        round(predicted[1])
    )

    cv2.drawMarker(
        debug,
        predicted_center,
        (255, 0, 255),
        cv2.MARKER_CROSS,
        26,
        2
    )

    cv2.putText(
        debug,
        f"STL predicted {LABELS[weak_index]}",
        (
            predicted_center[0] + 12,
            predicted_center[1] + 25
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 0, 255),
        2
    )

    accepted = sum(
        detection is not None
        for detection in results
    )

    cv2.putText(
        debug,
        f"Detected candidates: {accepted}/4",
        (30, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    return results, debug


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        required=True,
        help="Path to the RGB image"
    )

    parser.add_argument(
        "--output",
        default="/home/foundry/screw_images/model_guided_result.png",
        help="Where to save the annotated result"
    )

    args = parser.parse_args()

    # Load the camera image.
    image = cv2.imread(args.image)

    if image is None:
        raise FileNotFoundError(args.image)

    # Run the model-guided screw detection.
    detections, debug = model_guided_detect(image)

    # Save the annotated image.
    output_path = Path(args.output)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    saved = cv2.imwrite(
        str(output_path),
        debug
    )

    if not saved:
        raise RuntimeError(
            f"Could not save result to {output_path}"
        )

    # Print detected screw locations.
    for label, detection in zip(LABELS, detections):
        if detection is None:
            print(f"{label}: NOT CONFIRMED")
        else:
            u, v, radius, support = detection

            print(
                f"{label}: center=({u:.1f}, {v:.1f}), "
                f"radius={radius:.1f}, "
                f"edge support={support:.2f}"
            )

    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
