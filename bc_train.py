import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import time

# ===== 1. 数据集定义 =====
class GraspDataset(Dataset):
    def __init__(self, pkl_path):
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)

        self.observations = data["observations"]
        self.actions = data["actions"]

        # 过滤掉 obs 是 None 的
        self.samples = []
        for obs, act in zip(self.observations, self.actions):
            if obs is not None:
                self.samples.append((obs, act))
        print(f"✅ 共加载有效样本: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        obs, action = self.samples[idx]

        # 提取 RGB 和 depth
        img = obs["img"].astype(np.float32) / 255.0  # (256, 256, 3) 归一化
        depth = obs["depth"].astype(np.float32)      # (256, 256)

        # 拼接成 4 通道
        depth = np.expand_dims(depth, axis=-1)       # (256, 256, 1)













        img_depth = np.concatenate([img, depth], axis=-1)  # (256, 256, 4)

        # HWC -> CHW
        img_depth = np.transpose(img_depth, (2, 0, 1))  # (4, 256, 256)

        # 转 torch
        img_depth = torch.tensor(img_depth, dtype=torch.float32)
        action = torch.tensor(action, dtype=torch.float32)

        return img_depth, action


# ===== 2. 简单 CNN + MLP 网络 =====
class BCPolicy(nn.Module):
    def __init__(self, action_dim=7):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(4, 16, 5, stride=2, padding=2),  # (B,16,128,128)
            nn.ReLU(),
            nn.Conv2d(16, 32, 5, stride=2, padding=2), # (B,32,64,64)
            nn.ReLU(),
            nn.Conv2d(32, 64, 5, stride=2, padding=2), # (B,64,32,32)
            nn.ReLU(),
            nn.Conv2d(64, 128, 5, stride=2, padding=2),# (B,128,16,16)
            nn.ReLU(),
            nn.Flatten()
        )
        self.fc = nn.Sequential(
            nn.Linear(128 * 16 * 16, 512),
            nn.ReLU(),
            nn.Linear(512, action_dim)
        )

    def forward(self, x):
        x = self.cnn(x)
        x = self.fc(x)
        return x


# ===== 3. 训练流程 =====
def train_bc(pkl_path, epochs=3, batch_size=16, lr=1e-4, save_path="bc_policy_large1.pt"):
    dataset = GraspDataset(pkl_path)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BCPolicy(action_dim=7).to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    total_start_time = time.time()

    for epoch in range(epochs):
        epoch_start_time = time.time()
        model.train()
        total_loss = 0.0
        for imgs, acts in dataloader:
            imgs = imgs.to(device)
            acts = acts.to(device)

            pred_acts = model(imgs)
            loss = criterion(pred_acts, acts)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * imgs.size(0)

        avg_loss = total_loss / len(dataset)
        epoch_end_time = time.time()  # [计时] 当前 epoch 结束
        print(f"Epoch [{epoch+1}/{epochs}] Loss: {avg_loss:.6f} | 用时: {epoch_end_time - epoch_start_time:.2f} 秒")
#        print(f"Epoch [{epoch+1}/{epochs}] Loss: {avg_loss:.6f}")

    total_end_time = time.time()  # [计时] 总时间结束
    print(f"⏱️ 总训练时间: {(total_end_time - total_start_time)/60:.2f} 分钟")

    torch.save(model.state_dict(), save_path)
    print(f"💾 模型已保存到 {save_path}")


if __name__ == "__main__":
    train_bc("demos1.pkl", epochs=3, batch_size=16, lr=1e-4)

