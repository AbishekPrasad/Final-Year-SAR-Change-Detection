import cv2
import numpy as np
import rasterio
import matplotlib.pyplot as plt


# ======================================================
# LOAD RGB TIFF (FLOAT SAFE)
# ======================================================
def load_rgb(path):

    with rasterio.open(path) as src:
        img = src.read().astype(np.float32)

    rgb = np.transpose(img, (1, 2, 0))

    # Normalize for display
    if rgb.max() > 1:
        rgb = rgb / 255.0
    else:
        rgb = rgb / (rgb.max() + 1e-6)

    return np.ascontiguousarray(rgb)


# ======================================================
# DRAW RECTANGLE OVERLAYS (SEPARATE)
# ======================================================
def rectangle_overlays(t2_float, mask_float):

    img = (t2_float * 255).astype(np.uint8)
    mask = (mask_float * 255).astype(np.uint8)

    # Masks
    green_mask = ((mask[:,:,1] > 0) & (mask[:,:,0] == 0)).astype(np.uint8) * 255
    red_mask   = ((mask[:,:,0] > 0) & (mask[:,:,1] == 0)).astype(np.uint8) * 255

    green_cnts, _ = cv2.findContours(
        green_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    red_cnts, _ = cv2.findContours(
        red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # ---- GREEN RECTANGLES ----
    green_overlay = img.copy()
    for cnt in green_cnts:
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(green_overlay, (x, y), (x+w, y+h), (0,255,0), 1)

    # ---- RED RECTANGLES ----
    red_overlay = img.copy()
    for cnt in red_cnts:
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(red_overlay, (x, y), (x+w, y+h), (255,0,0), 1)

    return (
        green_overlay.astype(np.float32)/255,
        red_overlay.astype(np.float32)/255
    )


# ======================================================
# RUN
# ======================================================
folder = "raw_data/40.7573_-74.0018"

t1   = load_rgb(f"{folder}/t1_RGB.tif")
t2   = load_rgb(f"{folder}/t2_RGB.tif")
mask = load_rgb(f"{folder}/mask_color_RGB.tif")

green_ov, red_ov = rectangle_overlays(t2, mask)

plt.figure(figsize=(16,6))

# ---- T1 ----
plt.subplot(1,5,1)
plt.imshow(t1)
plt.title("T1 (Before)")
plt.axis("off")

# ---- T2 ----
plt.subplot(1,5,2)
plt.imshow(t2)
plt.title("T2 (After)")
plt.axis("off")

# ---- Mask ----
plt.subplot(1,5,3)
plt.imshow(mask)
plt.title("Mask")
plt.axis("off")

# ---- GREEN RECTANGLES ----
plt.subplot(1,5,4)
plt.imshow(green_ov)
plt.title("Construction (Green Boxes)")
plt.axis("off")

# ---- RED RECTANGLES ----
plt.subplot(1,5,5)
plt.imshow(red_ov)
plt.title("Demolition (Red Boxes)")
plt.axis("off")

plt.tight_layout()
plt.show()