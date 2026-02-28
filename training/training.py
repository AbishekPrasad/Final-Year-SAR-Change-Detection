import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import torch.nn.functional as F
import rasterio
from tqdm import tqdm
import matplotlib.pyplot as plt


# ======================================================
# CONFIG
# ======================================================
DATA_ROOT = "raw_data"
BATCH_SIZE = 4
EPOCHS = 50
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ======================================================
# DATA LOADING
# ======================================================
def load_rgb(path):

    with rasterio.open(path) as src:
        img = src.read().astype(np.float32)

    img = np.transpose(img, (1, 2, 0))

    # Normalize
    if img.max() > 1:
        img = img / 255.0
    else:
        img = img / (img.max() + 1e-6)

    return img


def mask_to_class(mask):

    label = np.zeros(mask.shape[:2], dtype=np.int64)

    green = (mask[:, :, 1] > 0) & (mask[:, :, 0] == 0)
    red   = (mask[:, :, 0] > 0) & (mask[:, :, 1] == 0)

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
        mask = load_rgb(m_path)

        label = mask_to_class(mask)

        # Convert to tensors
        t1 = torch.from_numpy(t1).permute(2, 0, 1).float()
        t2 = torch.from_numpy(t2).permute(2, 0, 1).float()
        label = torch.from_numpy(label).long()

        # ---- FORCE SIZE = 256 × 256 ----
        t1 = F.interpolate(t1.unsqueeze(0), size=(256, 256),
                           mode="bilinear", align_corners=False).squeeze(0)

        t2 = F.interpolate(t2.unsqueeze(0), size=(256, 256),
                           mode="bilinear", align_corners=False).squeeze(0)

        label = F.interpolate(label.unsqueeze(0).unsqueeze(0).float(),
                              size=(256, 256),
                              mode="nearest").squeeze().long()

        return t1, t2, label


# ======================================================
# MODEL
# ======================================================
def conv_block(in_c, out_c):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, 3, padding=1),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_c, out_c, 3, padding=1),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
    )


class Encoder(nn.Module):

    def __init__(self, in_c):
        super().__init__()

        self.c1 = conv_block(in_c, 64)
        self.p1 = nn.MaxPool2d(2)

        self.c2 = conv_block(64, 128)
        self.p2 = nn.MaxPool2d(2)

        self.c3 = conv_block(128, 256)
        self.p3 = nn.MaxPool2d(2)

        self.c4 = conv_block(256, 512)

    def forward(self, x):

        x1 = self.c1(x)
        x2 = self.c2(self.p1(x1))
        x3 = self.c3(self.p2(x2))
        x4 = self.c4(self.p3(x3))

        return x1, x2, x3, x4


def center_crop(enc_feat, target_feat):
    _, _, h, w = target_feat.shape
    return enc_feat[:, :, :h, :w]


class SiameseUNet(nn.Module):

    def __init__(self, in_c=3, num_classes=3):
        super().__init__()

        self.encoder = Encoder(in_c)

        self.up1 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.c5 = conv_block(512, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.c6 = conv_block(256, 128)

        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.c7 = conv_block(128, 64)

        self.out = nn.Conv2d(64, num_classes, 1)

    def forward(self, t1, t2):

        e1a, e2a, e3a, e4a = self.encoder(t1)
        e1b, e2b, e3b, e4b = self.encoder(t2)

        d4 = torch.abs(e4a - e4b)
        d3 = torch.abs(e3a - e3b)
        d2 = torch.abs(e2a - e2b)
        d1 = torch.abs(e1a - e1b)

        x = self.up1(d4)
        d3 = center_crop(d3, x)
        x = self.c5(torch.cat([x, d3], dim=1))

        x = self.up2(x)
        d2 = center_crop(d2, x)
        x = self.c6(torch.cat([x, d2], dim=1))

        x = self.up3(x)
        d1 = center_crop(d1, x)
        x = self.c7(torch.cat([x, d1], dim=1))

        return self.out(x)


# ======================================================
# TRAINING
# ======================================================
def main():

    dataset = ChangeDataset(DATA_ROOT)

    val_size = int(0.2 * len(dataset))
    train_size = len(dataset) - val_size

    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set,
                              batch_size=BATCH_SIZE,
                              shuffle=True,
                              num_workers=2,
                              pin_memory=True)

    val_loader = DataLoader(val_set,
                            batch_size=BATCH_SIZE,
                            shuffle=False,
                            num_workers=2,
                            pin_memory=True)

    model = SiameseUNet().to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    train_losses = []
    val_losses = []

    for epoch in range(EPOCHS):

        # ---- TRAIN ----
        model.train()
        train_loss = 0

        for t1, t2, label in tqdm(train_loader, desc=f"Train {epoch+1}"):

            t1, t2, label = t1.to(DEVICE), t2.to(DEVICE), label.to(DEVICE)

            pred = model(t1, t2)
            loss = criterion(pred, label)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)
        train_losses.append(train_loss)

        # ---- VALIDATION ----
        model.eval()
        val_loss = 0

        with torch.no_grad():
            for t1, t2, label in val_loader:

                t1, t2, label = t1.to(DEVICE), t2.to(DEVICE), label.to(DEVICE)

                pred = model(t1, t2)
                loss = criterion(pred, label)

                val_loss += loss.item()

        val_loss /= len(val_loader)
        val_losses.append(val_loss)

        print(f"Epoch {epoch+1} | Train: {train_loss:.4f} | Val: {val_loss:.4f}")

    # ---- SAVE MODEL ----
    torch.save(model.state_dict(), "siamese_unet.pth")

    # ---- PLOT LOSS ----
    plt.figure(figsize=(8,5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.grid()

    plt.savefig("loss_curve.png", dpi=300)
    plt.show()


# ======================================================
# WINDOWS SAFE ENTRY POINT
# ======================================================
if __name__ == "__main__":
    main()