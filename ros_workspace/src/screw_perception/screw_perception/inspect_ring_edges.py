
import cv2
import numpy as np

# Load our saved RGB image.
image = cv2.imread("/home/foundry/screw_images/screw_01.png")

if image is None:
    raise FileNotFoundError("Could not load screw_01.png")

# Resize for faster processing.
scale = 0.5
small = cv2.resize(image, None, fx=scale, fy=scale)

# Convert to LAB to examine brightness separately from color.
lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
lightness = lab[:, :, 0]

# Dark regions are potential housing areas.
_, mask = cv2.threshold(
    lightness, 115, 255, cv2.THRESH_BINARY_INV
)

# Join nearby dark areas and remove small noise.
kernel = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE, (11, 11)
)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

# Look for connected dark regions.
contours, _ = cv2.findContours(
    mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)

debug = small.copy()

for contour in contours:
    area = cv2.contourArea(contour)

    # Ignore very small or very large regions.
    if area < 5000 or area > 100000:
        continue

    if len(contour) < 5:
        continue

    ellipse = cv2.fitEllipse(contour)

    # Draw potential housing ellipses.
    cv2.ellipse(debug, ellipse, (0, 255, 0), 2)

    center = ellipse[0]
    print(f"Candidate center: {center}, area: {area:.0f}")

cv2.imwrite(
    "/home/foundry/screw_images/housing_mask.png",
    mask
)

cv2.imwrite(
    "/home/foundry/screw_images/housing_candidates.png",
    debug
)

print("Saved housing_mask.png and housing_candidates.png")
