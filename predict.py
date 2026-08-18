# -*- coding: utf-8 -*-
"""MNIST 第五步(2)：识别演示——加载模型，识别手写数字"""
import os
import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model.pth')


# ---- 定义网络（结构和训练时完全一致才能加载权重）----
class SimpleCNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = torch.nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = torch.nn.MaxPool2d(2, 2)
        self.fc1 = torch.nn.Linear(64 * 7 * 7, 128)
        self.fc2 = torch.nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# ---- 加载模型 ----
model = SimpleCNN()
model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
model.eval()

# ---- 加载测试集 ----
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
test_data = datasets.MNIST(root=DATA_DIR, train=False, download=True, transform=transform)
test_loader = DataLoader(test_data, batch_size=1, shuffle=True)

# ---- 识别10张随机图并画出来 ----
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
with torch.no_grad():
    for i in range(10):
        image, label = next(iter(test_loader))   # 每次取1张
        outputs = model(image)
        probs = torch.softmax(outputs, dim=1)     # 分数转成概率
        pred = torch.max(outputs, 1)[1].item()    # 预测的数字
        conf = probs[0, pred].item()              # 预测的置信度

        ax = axes[i // 5][i % 5]
        ax.imshow(image.squeeze(), cmap='gray')
        correct = 'OK' if pred == label.item() else 'X'
        ax.set_title(f'Pred:{pred} True:{label.item()} [{correct}] {conf:.0%}')
        ax.axis('off')

plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'predict_demo.png'), dpi=150)
print('识别演示图已保存: mnist\\predict_demo.png')
