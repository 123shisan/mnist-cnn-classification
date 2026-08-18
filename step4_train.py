# -*- coding: utf-8 -*-
"""MNIST 第四步：训练 CNN"""
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# ---- 数据准备（沿用第二步）----
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
train_data = datasets.MNIST(root=DATA_DIR, train=True, download=True, transform=transform)
test_data  = datasets.MNIST(root=DATA_DIR, train=False, download=True, transform=transform)
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_data, batch_size=64, shuffle=False)

# ---- 复用第三步的网络 ----
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# ---- 创建模型、损失函数、优化器 ----
model = SimpleCNN()
criterion = nn.CrossEntropyLoss()   # 交叉熵损失
optimizer = optim.Adam(model.parameters(), lr=0.001)  # Adam优化器，学习率0.001

# ---- 训练 ----
epochs = 5
for epoch in range(epochs):
    model.train()   # 训练模式
    running_loss = 0.0
    for images, labels in train_loader:
        optimizer.zero_grad()        # ① 清空梯度
        outputs = model(images)      # ② 前向: 预测
        loss = criterion(outputs, labels)  # ③ 算损失
        loss.backward()              # ④ 反向: 算梯度
        optimizer.step()             # ⑤ 更新权重
        running_loss += loss.item()
    avg_loss = running_loss / len(train_loader)
    print(f'第{epoch+1}轮完成 | 平均损失: {avg_loss:.4f}')

print()
print('===== 训练完成 =====')

# ---- 测试：用没见过的测试集评估 ----
model.eval()   # 评估模式
correct = 0
total = 0
with torch.no_grad():   # 测试不需要算梯度，省内存
    for images, labels in test_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)  # 取分数最大的类别
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f'测试集准确率: {correct}/{total} = {100*correct/total:.2f}%')
