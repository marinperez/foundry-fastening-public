"""Debug images of what screw_cell sees (pure OpenCV, no ROS). Published on /screw_cell/debug/compressed.

  draw_frame : one screw-detection frame: the ring area searched (blue), every candidate circle (yellow),
               the four heads it chose with their IDs (green), and whether the frame was used.
  draw_order : after averaging, the final head positions (the ones the arm aims at) projected into the image,
               labelled "S<id> #<drive order>", joined in drive order.
  to_jpeg    : half-size JPEG bytes for a CompressedImage.
"""
import cv2
import numpy as np

BLUE, YELLOW, GREEN, RED, WHITE = (255, 160, 0), (0, 255, 255), (0, 255, 0), (0, 0, 255), (255, 255, 255)
ORANGE = (0, 140, 255)      # empty holes


def _text(image, text, xy, color, scale=1.4):
    cv2.putText(image, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5)
    cv2.putText(image, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def draw_frame(image, view, heads, status, used):
    """view: dict(outer, inner, candidates[, rims]) from find_screw_pixels (colour-image pixels); heads: list or None."""
    out = image.copy()
    if view:
        cv2.polylines(out, [view["outer"]], True, BLUE, 3)
        cv2.polylines(out, [view["inner"]], True, BLUE, 2)
        for c in view["candidates"]:
            cv2.circle(out, (round(c["x"]), round(c["y"])), round(c["r"]), YELLOW, 1)
        for c in view.get("rims", []):                  # every head rim found (head_rim), white
            cv2.circle(out, (round(c["x"]), round(c["y"])), max(1, round(c["rim_r"])), WHITE, 1)
    for h in heads or []:
        x, y = round(h.px[0]), round(h.px[1])
        hole = getattr(h, "kind", "screw") == "hole"
        cv2.circle(out, (x, y), 18, ORANGE if hole else GREEN, 3)
        cv2.circle(out, (x, y), 3, RED, -1)
        _text(out, f"{'H' if hole else 'S'}{h.id}", (x + 22, y - 18), ORANGE if hole else GREEN)
    _text(out, ("USED: " if used else "REJECTED: ") + status, (25, 60), GREEN if used else RED)
    return out


def draw_order(image, K, R, t, heads_in_order):
    """Project the final (averaged) head points into `image`, taken from camera pose (R, t) in base_link."""
    out = image.copy()
    pixels = []
    for h in heads_in_order:
        cam = R.T @ (np.asarray(h.point) - t)
        pixels.append((round(K[0, 0] * cam[0] / cam[2] + K[0, 2]), round(K[1, 1] * cam[1] / cam[2] + K[1, 2])))
    for a, b in zip(pixels, pixels[1:]):
        cv2.arrowedLine(out, a, b, WHITE, 2, tipLength=0.05)
    for k, (h, (x, y)) in enumerate(zip(heads_in_order, pixels), start=1):
        cv2.circle(out, (x, y), 18, GREEN, 3)
        cv2.circle(out, (x, y), 3, RED, -1)
        _text(out, f"S{h.id} #{k}", (x + 22, y - 18), GREEN)
    _text(out, "DRIVE ORDER: " + "  ".join(f"#{k}=S{h.id}" for k, h in enumerate(heads_in_order, start=1)),
          (25, 60), GREEN)
    return out


def to_jpeg(image, scale=0.5, quality=75):
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return data.tobytes() if ok else None
