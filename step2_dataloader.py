# -*- coding: utf-8 -*-
"""MNIST 第二步：数据加载器 + 可视化"""
import os
import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

# ---- 1. 预处理：转张量 + 归一化 ----
transform = transforms.Compose([
    transforms.ToTensor(),                    # 图片→张量, 像素/255变成0~1
    transforms.Normalize((0.1307,), (0.3081,))  # 归一化: (x-0.13)/0.31 (MNIST标准值)
])

# ---- 2. 加载数据（这次用 transform）----
train_data = datasets.MNIST(root=DATA_DIR, train=True, download=True, transform=transform)
test_data  = datasets.MNIST(root=DATA_DIR, train=False, download=True, transform=transform)

# ---- 3. 创建数据加载器 ----
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_data, batch_size=64, shuffle=False)

# 取一批看看
dataiter = iter(train_loader)
images, labels = next(dataiter)
print('===== 数据加载器 =====')
print('一批的形状:', images.shape, ' (批次×通道×高×宽)')
print('一批的标签:', labels.shape)
print('归一化后像素范围:', round(images.min().item(),2), '~', round(images.max().item(),2))

# ---- 4. 可视化：画出前10张图 ----
print()
print('===== 可视化前10张图 =====')
fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for i in range(10):
    img = images[i].squeeze()  # 去掉通道维度 [28,28]
    ax = axes[i//5][i%5]
    ax.imshow(img, cmap='gray')  # 灰度显示
    ax.set_title(f'Label: {labels[i].item()}')
    ax.axis('off')
plt.tight_layout()
# 保存图片而不是弹窗（服务器环境无法弹窗）
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sample_images.png'), dpi=150)
print('图片已保存到: mnist\\sample_images.png')
