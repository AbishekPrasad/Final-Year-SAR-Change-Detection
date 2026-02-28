import glob
import torch
import numpy as np
from torch.utils.data import Dataset


class ChangeDataset(Dataset):

    def __init__(self, root):

        self.A = sorted(glob.glob(root + "/A/*.npy"))
        self.B = sorted(glob.glob(root + "/B/*.npy"))
        self.M = sorted(glob.glob(root + "/MASK/*.npy"))

        assert len(self.A) == len(self.B) == len(self.M), \
            "Dataset size mismatch!"

    def __len__(self):
        return len(self.A)

    def __getitem__(self, i):

        a = np.load(self.A[i])
        b = np.load(self.B[i])
        m = np.load(self.M[i])

        # =================================================
        # 🔥 SAFE AUGMENTATION (NO NEGATIVE STRIDES)
        # =================================================
        if np.random.rand() > 0.5:

            a = np.flip(a, axis=2).copy()
            b = np.flip(b, axis=2).copy()
            m = np.flip(m, axis=1).copy()

        # Convert to tensor
        a = torch.from_numpy(a).float()
        b = torch.from_numpy(b).float()
        m = torch.from_numpy(m).float().unsqueeze(0)

        return a, b, m