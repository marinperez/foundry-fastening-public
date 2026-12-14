"""Draw screw labels, drive order and path on an image (OpenCV only, no ROS)."""
import cv2

GREY, GREEN, YELLOW, RED = (160, 160, 160), (0, 200, 0), (0, 220, 255), (0, 0, 255)


def draw(img, seq, step, scale):
    """step = index being driven now (done ones filled green); -1 = nothing started; None = show all."""
    out = img.copy()
    k = max(1.0, img.shape[1] / 960.0)          # sizes were tuned for a 960 px wide image
    th = max(1, round(2 * k))
    pts = [(round(h.px[0] * scale), round(h.px[1] * scale)) for h in seq]
    for i in range(len(seq) - 1):
        cv2.arrowedLine(out, pts[i], pts[i + 1], GREY, th, tipLength=0.08)
    for i, (h, c) in enumerate(zip(seq, pts)):
        if step is None:
            col, fill = YELLOW, False
        elif i < step:
            col, fill = GREEN, True
        elif i == step:
            col, fill = RED, True
        else:
            col, fill = GREY, False
        cv2.circle(out, c, round(22 * k), col, -1 if fill else round(3 * k))
        cv2.putText(out, str(i + 1), (c[0] - round(9 * k), c[1] + round(9 * k)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9 * k, (0, 0, 0) if fill else col, th)
        cv2.putText(out, f'S{h.id}', (c[0] + round(28 * k), c[1] - round(18 * k)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8 * k, col, th)
    msg = 'order (circle = drive order, S = label)' if step is None else (
        'start' if step < 0 else f'driving #{step + 1}: S{seq[step].id}' if step < len(seq) else 'done')
    cv2.putText(out, msg, (12, round(30 * k)), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * k, (255, 255, 255), th)
    return out
