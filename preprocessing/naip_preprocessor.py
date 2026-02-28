import os
import numpy as np
import torch
from torch.utils.data import Dataset
import rasterio


# ======================================================
# LOAD RGB TIFF (FLOAT SAFE)
# ======================================================
def load_rgb(path):

    with rasterio.open(path) as src:
        img = src.read().astype(np.float32)

    rgb = np.transpose(img, (1,2,0))

    if rgb.max() > 1:
        rgb = rgb / 255.0
    else:
        rgb = rgb / (rgb.max() + 1e-6)

    return rgb


# ======================================================
# CONVERT COLOR MASK → CLASS LABEL
# ======================================================
def mask_to_class(mask_rgb):

    label = np.zeros(mask_rgb.shape[:2], dtype=np.int64)

    green = (mask_rgb[:,:,1] > 0) & (mask_rgb[:,:,0] == 0)
    red   = (mask_rgb[:,:,0] > 0) & (mask_rgb[:,:,1] == 0)

    label[green] = 1
    label[red] = 2

    return label


# ======================================================
# DATASET
# ======================================================
class ChangeDataset(Dataset):

    def __init__(self, root):

        self.samples = []

        for loc in os.listdir(root):

            p = os.path.join(root, loc)
            if not os.path.isdir(p):
                continue

            t1 = os.path.join(p, "t1_RGB.tif")
            t2 = os.path.join(p, "t2_RGB.tif")
            m  = os.path.join(p, "mask_color_RGB.tif")

            if os.path.exists(t1) and os.path.exists(t2) and os.path.exists(m):
                self.samples.append((t1, t2, m))

        print("Samples:", len(self.samples))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        t1_path, t2_path, m_path = self.samples[idx]

        t1 = load_rgb(t1_path)
        t2 = load_rgb(t2_path)
        mask_rgb = load_rgb(m_path)

        label = mask_to_class(mask_rgb)

        t1 = torch.from_numpy(t1).permute(2,0,1).float()
        t2 = torch.from_numpy(t2).permute(2,0,1).float()
        label = torch.from_numpy(label).long()

        return t1, t2, label