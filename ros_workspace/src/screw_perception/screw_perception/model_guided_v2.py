
"""
Task 7: Find four screw heads using image edges and STL geometry.

Unlike the previous version, this detector does not start from
four fixed image positions. It looks for screw candidates first,
then checks whether four of them match the STL hole pattern.

This is an experimental version for testing on new camera views.
"""

import argparse
import itertools
import math
from pathlib import Path

import cv2
import numpy as np


# The STL has four holes arranged in a square.
# We use that relationship, not fixed pixel coordinates.
STL_HOLE_SPACING = 42.43


def circle_edge_support(edges, x, y, radius):
    """Measure how closely a proposed circle follows image edges."""

    height, width = edges.shape
    matches = 0
    samples = 48

    for angle in np.linspace(
        0, 2 * math.pi, samples, endpoint=False
    ):
        px = round(x + radius * math.cos(angle))
        py = round(y + radius * math.sin(angle))

        if not (2 <= px < width - 2 and 2 <= py < height - 2):
            continue

        region = edges[py - 2:py + 3, px - 2:px + 3]

        if np.any(region):
            matches += 1

    return matches / samples


def screw_appearance_score(hsv, x, y, radius):
    """Check whether the inside of a circle looks metallic and bright."""

    height, width = hsv.shape[:2]

    half = round(radius * 1.6) + 2
    x0 = max(0, round(x) - half)
    y0 = max(0, round(y) - half)
    x1 = min(width, round(x) + half + 1)
    y1 = min(height, round(y) + half + 1)

    if x1 <= x0 or y1 <= y0:
        return 0.0

    crop = hsv[y0:y1, x0:x1]

    yy, xx = np.ogrid[y0:y1, x0:x1]
    distance = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)

    inside = distance <= radius * 0.70
    outside = (distance >= radius * 1.10) & (
        distance <= radius * 1.50
    )

    if not inside.any() or not outside.any():
        return 0.0

    saturation = crop[:, :, 1]
    brightness = crop[:, :, 2]

    # The screw tops in our images are relatively bright metal.
    bright_fraction = np.mean(
        (brightness[inside] > 145)
        & (saturation[inside] < 125)
    )

    inside_mean = float(np.mean(brightness[inside]))
    outside_mean = float(np.mean(brightness[outside]))

    # A bright metal head should stand out from its surroundings.
    contrast = np.clip(
        (inside_mean - outside_mean + 15) / 80,
        0,
        1
    )

    return float(0.65 * bright_fraction + 0.35 * contrast)


def find_candidates(image):
    """Search the full image for possible screw-head circles."""

    # Work at half resolution to reduce processing time.
    scale = 0.5
    small = cv2.resize(
        image, None, fx=scale, fy=scale,
        interpolation=cv2.INTER_AREA
    )

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

    # Enhance local contrast and reduce noise.
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
    edges = cv2.Canny(blurred, 60, 130)

    all_candidates = []

    # Use two sensitivity levels to avoid relying on one threshold.
    for threshold in (13, 18):
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.0,
            minDist=12,
            param1=110,
            param2=threshold,
            minRadius=7,
            maxRadius=27
        )

        if circles is None:
            continue

        for x, y, radius in circles[0]:
            x = float(x)
            y = float(y)
            radius = float(radius)

            edge_score = circle_edge_support(
                edges, x, y, radius
            )

            appearance = screw_appearance_score(
                hsv, x, y, radius
            )

            # Reject weak candidates early.
            if edge_score < 0.35:
                continue

            if appearance < 0.30:
                continue

            quality = (
                0.60 * edge_score
                + 0.40 * appearance
            )

            # Convert coordinates to original image size.
            all_candidates.append({
                "x": x / scale,
                "y": y / scale,
                "r": radius / scale,
                "quality": quality,
                "edge": edge_score,
                "appearance": appearance,
            })

    # Sort by candidate quality.
    all_candidates.sort(
        key=lambda c: c["quality"],
        reverse=True
    )

    # Remove duplicate circles detected at different thresholds.
    unique = []

    for candidate in all_candidates:
        duplicate = any(
            math.hypot(
                candidate["x"] - other["x"],
                candidate["y"] - other["y"]
            ) < max(12, 0.55 * other["r"])
            for other in unique
        )

        if not duplicate:
            unique.append(candidate)

    # Limit the geometric search to the strongest candidates.
    return unique[:55]


def geometry_score(four):
    """Check whether four centers form a plausible projected square."""

    points = np.array(
        [[c["x"], c["y"]] for c in four],
        dtype=np.float64
    )

    radii = np.array(
        [c["r"] for c in four],
        dtype=np.float64
    )

    if np.min(radii) <= 0:
        return None

    # Screw heads should have reasonably similar apparent sizes.
    radius_ratio = np.max(radii) / np.min(radii)

    if radius_ratio > 2.0:
        return None

    # A square has diagonals sharing a midpoint.
    # Test all three ways to pair four points into diagonals.
    pairings = [
        ((0, 1), (2, 3)),
        ((0, 2), (1, 3)),
        ((0, 3), (1, 2)),
    ]

    best = None

    for (a, b), (c, d) in pairings:
        p1 = points[a]
        p2 = points[b]
        p3 = points[c]
        p4 = points[d]

        diagonal_a = p2 - p1
        diagonal_b = p4 - p3

        length_a = np.linalg.norm(diagonal_a)
        length_b = np.linalg.norm(diagonal_b)

        if min(length_a, length_b) < 80:
            continue

        if max(length_a, length_b) / min(
            length_a, length_b
        ) > 1.75:
            continue

        midpoint_a = (p1 + p2) / 2
        midpoint_b = (p3 + p4) / 2

        midpoint_error = np.linalg.norm(
            midpoint_a - midpoint_b
        )

        typical_length = (length_a + length_b) / 2

        normalized_error = midpoint_error / typical_length

        # A projected square should remain approximately
        # a parallelogram for moderate viewing angles.
        if normalized_error > 0.10:
            continue

        # Reject nearly parallel or collapsed diagonals.
        cross = abs(np.cross(
            diagonal_a, diagonal_b
        ))

        sin_angle = cross / (length_a * length_b)

        if sin_angle < 0.55:
            continue

        diagonal_ratio = min(
            length_a, length_b
        ) / max(length_a, length_b)

        quality = (
            1.0
            - 2.5 * normalized_error
            - 0.25 * (1 - diagonal_ratio)
            - 0.10 * (radius_ratio - 1)
        )

        if best is None or quality > best:
            best = quality

    return best


def find_best_group(candidates):
    """Find the most geometrically consistent group of four screws."""

    if len(candidates) < 4:
        return None

    best_group = None
    best_score = -float("inf")

    # Try combinations of candidate screw heads.
    for indices in itertools.combinations(
        range(len(candidates)), 4
    ):
        group = [candidates[i] for i in indices]

        geometry = geometry_score(group)

        if geometry is None:
            continue

        appearance = np.mean([
            c["quality"] for c in group
        ])

        score = 0.60 * geometry + 0.40 * appearance

        if score > best_score:
            best_score = score
            best_group = group

    return best_group


def draw_results(image, candidates, screws):
    """Save visualizations for debugging and validation."""

    candidate_debug = image.copy()
    result = image.copy()

    # Yellow circles: potential screw-head locations.
    for candidate in candidates:
        center = (
            round(candidate["x"]),
            round(candidate["y"])
        )

        cv2.circle(
            candidate_debug,
            center,
            round(candidate["r"]),
            (0, 255, 255),
            2
        )

    if screws is None:
        cv2.putText(
            result,
            "NO VALID FOUR-SCREW GROUP",
            (30, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            3
        )

        return candidate_debug, result

    # Sort by image height, then horizontal position.
    # Labels are provisional until model alignment is available.
    screws = sorted(
        screws,
        key=lambda c: (c["y"], c["x"])
    )

    for i, screw in enumerate(screws, start=1):
        x = screw["x"]
        y = screw["y"]
        radius = screw["r"]

        center = (round(x), round(y))

        cv2.circle(
            result, center, round(radius),
            (0, 255, 0), 2
        )

        cv2.circle(
            result, center, 4,
            (0, 0, 255), -1
        )

        cv2.putText(
            result,
            f"S{i} ({x:.0f}, {y:.0f})",
            (center[0] + 10, center[1] - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    return candidate_debug, result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        required=True
    )

    parser.add_argument(
        "--output",
        default=None
    )

    args = parser.parse_args()

    image = cv2.imread(args.image)

    if image is None:
        raise FileNotFoundError(args.image)

    # Step 1: Find candidates throughout the image.
    candidates = find_candidates(image)

    print(f"Found {len(candidates)} candidate circles.")

    # Step 2: Check which four match our STL hole pattern.
    screws = find_best_group(candidates)

    # Step 3: Draw the results.
    candidate_debug, result = draw_results(
        image, candidates, screws
    )

    image_path = Path(args.image)

    if args.output:
        result_path = Path(args.output)
    else:
        result_path = (
            image_path.parent /
            f"{image_path.stem}_v2_result.png"
        )

    candidate_path = (
        result_path.parent /
        f"{result_path.stem}_candidates.png"
    )

    result_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    cv2.imwrite(str(candidate_path), candidate_debug)
    cv2.imwrite(str(result_path), result)

    if screws is None:
        print("No geometrically valid group of four found.")
    else:
        print("Found a possible four-screw group:")

        for i, screw in enumerate(screws, start=1):
            print(
                f"S{i}: "
                f"({screw['x']:.1f}, {screw['y']:.1f}), "
                f"radius={screw['r']:.1f}, "
                f"quality={screw['quality']:.2f}"
            )

    print(f"Saved: {result_path}")
    print(f"Candidates: {candidate_path}")


if __name__ == "__main__":
    main()
