# -*- coding: utf-8 -*-
"""MNIST 第三步：搭建 CNN 卷积神经网络"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNN(nn.Module):
    """一个简单的CNN：2层卷积 + 2层池化 + 全连接分类"""

    def __init__(self):
        super().__init__()
        # 第1层卷积: 输入1个通道(黑白图) → 输出32个特征图, 卷积核3×3
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        # 第2层卷积: 32 → 64 个特征图
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        # 池化(共用): 2×2 区域取最大值, 尺寸减半
        self.pool = nn.MaxPool2d(2, 2)
        # 全连接: 特征图展平后 → 128 → 10类
        self.fc1 = nn.Linear(64 * 7 * 7, 128)   # 64通道 × 7×7
        self.fc2 = nn.Linear(128, 10)           # 输出10个数字的概率

    def forward(self, x):
        # 第1层: 卷积 → 激活 → 池化 (28×28 → 14×14)
        x = self.pool(F.relu(self.conv1(x)))
        # 第2层: 卷积 → 激活 → 池化 (14×14 → 7×7)
        x = self.pool(F.relu(self.conv2(x)))
        # 展平: [64,7,7] → [64*7*7=3136]
        x = x.view(x.size(0), -1)
        # 全连接层
        x = F.relu(self.fc1(x))
        x = self.fc2(x)          # 10个分数(未归一化)
        return x


# ---- 创建模型并打印结构 ----
model = SimpleCNN()
print('===== CNN 网络结构 =====')
print(model)
print()

# ---- 用一张假数据测试前向传播能否跑通 ----
fake_img = torch.randn(1, 1, 28, 28)   # 1张 28×28 黑白图
out = model(fake_img)
print('===== 前向传播测试 =====')
print('输入: 1张28×28图 → 输出形状:', out.shape, '(1×10: 10个数字的分数)')
print('输出的10个分数:', out.detach().numpy().round(3))
