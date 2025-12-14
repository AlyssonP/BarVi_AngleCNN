import os
import cv2
import glob
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


class AngleCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )

        self.head = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 2)     # saída: [sin(angle), cos(angle)]
        )

    def forward(self, x):
        x = self.features(x)
        x = x.flatten(1)
        x = self.head(x)
        return x


class AngleDataset(Dataset):
    def __init__(self, folder, img_size=128):
        self.img_size = img_size
        self.samples = []

        for file in glob.glob(folder + "/*.png"):
            base = os.path.basename(file)
            if "angle_" not in base:
                continue

            angle = float(base.split("angle_")[1].split(".")[0])
            self.samples.append((file, angle))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, angle = self.samples[idx]

        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (self.img_size, self.img_size))
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)

        angle_rad = np.deg2rad(angle)
        sin_a = np.sin(angle_rad)
        cos_a = np.cos(angle_rad)

        return torch.tensor(img), torch.tensor([sin_a, cos_a], dtype=torch.float32)


class AnglePredictor:
    def __init__(self, img_size=128, lr=1e-3, device=None):
        self.img_size = img_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model = AngleCNN().to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()
        print("Modelo Criado")

    def train(self, dataset_folder, epochs=20, batch=32, plot_loss=True):
        # Otimizações CUDA
        if self.device == "cuda":
            torch.backends.cudnn.benchmark = True

        print("Carregando Dataset...")
        ds = AngleDataset(dataset_folder, img_size=self.img_size)

        dl = DataLoader(
            ds,
            batch_size=batch,
            shuffle=True,
            num_workers=4,            # MULTI-THREAD
            pin_memory=True,          # melhora por CUDA
            prefetch_factor=2
        )
        print("Dataset carregado! Total de imagens:", len(ds))

        loss_history = []

        for epoch in range(epochs):
            self.model.train()
            total_loss = 0

            loop = tqdm(dl, desc=f"Epoch {epoch+1}/{epochs}", ncols=100)

            for X, y in loop:
                X, y = X.to(self.device), y.to(self.device)

                pred = self.model(X)
                loss = self.loss_fn(pred, y)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                total_loss += loss.item()

                loop.set_postfix(loss=loss.item())

            avg_loss = total_loss / len(dl)
            loss_history.append(avg_loss)

            print(f" [Epoch {epoch+1}/{epochs}] Loss Médio: {avg_loss:.6f}")


    def predict(self, img):
        patch = cv2.resize(img, (self.img_size, self.img_size))
        patch = patch.astype(np.float32) / 255.0
        patch = np.expand_dims(patch, axis=0)
        patch = np.expand_dims(patch, axis=0)

        t = torch.tensor(patch).to(self.device)

        with torch.no_grad():
            sin_a, cos_a = self.model(t)[0].cpu().numpy()

        angle = np.arctan2(sin_a, cos_a)
        angle_deg = np.degrees(angle) % 360

        return angle_deg

    def export_onnx(self, output_path="angle_model.onnx"):
        dummy = torch.randn(1, 1, self.img_size, self.img_size).to(self.device)

        torch.onnx.export(
            self.model,
            dummy,
            output_path,
            input_names=["input"],
            output_names=["angle_vector"],
            opset_version=18,
            do_constant_folding=True
        )

        print("Modelo exportado para:", output_path)
    