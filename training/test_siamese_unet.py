import os
import numpy as np
import torch
import torch.nn.functional as F
import rasterio
import matplotlib.pyplot as plt

from training import SiameseUNet   # or import your model file


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_ROOT = "raw_data"
MODEL_PATH = "siamese_unet.pth"


# ======================================================
# LOAD RGB TIFF
# ======================================================
def load_rgb(path):

    with rasterio.open(path) as src:
        img = src.read().astype(np.float32)

    img = np.transpose(img, (1, 2, 0))

    if img.max() > 1:
        img = img / 255.0
    else:
        img = img / (img.max() + 1e-6)

    return img


# ======================================================
# RESIZE TO 256
# ======================================================
def preprocess(img):

    t = torch.from_numpy(img).permute(2,0,1).float()

    t = F.interpolate(
        t.unsqueeze(0),
        size=(256,256),
        mode="bilinear",
        align_corners=False
    ).squeeze(0)

    return t


# ======================================================
# PREDICTION → COLOR MASK
# ======================================================
def label_to_color(pred):

    h, w = pred.shape
    color = np.zeros((h, w, 3), dtype=np.float32)

    color[pred == 1] = [0, 1, 0]  # green
    color[pred == 2] = [1, 0, 0]  # red

    return color


# ======================================================
# LOAD MODEL
# ======================================================
model = SiameseUNet().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()


# ======================================================
# GET 5 SAMPLES
# ======================================================
locations = os.listdir(DATA_ROOT)[:5]


for loc in locations:

    folder = os.path.join(DATA_ROOT, loc)

    t1 = load_rgb(os.path.join(folder, "t1_RGB.tif"))
    t2 = load_rgb(os.path.join(folder, "t2_RGB.tif"))
    gt = load_rgb(os.path.join(folder, "mask_color_RGB.tif"))

    t1_t = preprocess(t1).unsqueeze(0).to(DEVICE)
    t2_t = preprocess(t2).unsqueeze(0).to(DEVICE)

    # ---- PREDICT ----
    with torch.no_grad():
        pred = model(t1_t, t2_t)
        pred = torch.argmax(pred, dim=1).squeeze().cpu().numpy()

    pred_color = label_to_color(pred)

    # ---- DISPLAY ----
    plt.figure(figsize=(12,4))

    plt.subplot(1,4,1)
    plt.imshow(t1)
    plt.title("T1")
    plt.axis("off")

    plt.subplot(1,4,2)
    plt.imshow(t2)
    plt.title("T2")
    plt.axis("off")

    plt.subplot(1,4,3)
    plt.imshow(gt)
    plt.title("Ground Truth")
    plt.axis("off")

    plt.subplot(1,4,4)
    plt.imshow(pred_color)
    plt.title("Prediction")
    plt.axis("off")

    plt.suptitle(loc)
    plt.show()