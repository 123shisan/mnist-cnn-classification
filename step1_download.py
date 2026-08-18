# -*- coding: utf-8 -*-
"""MNIST 第一步：下载并查看数据"""
import os
import torch
from torchvision import datasets, transforms

# 数据保存路径
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

# 预处理：把图片转成张量（数字矩阵）
transform = transforms.ToTensor()

# 下载并加载训练集（train=True）
train_data = datasets.MNIST(root=DATA_DIR, train=True, download=True, transform=transform)

print('===== MNIST 数据集 =====')
print('训练集大小:', len(train_data), '张图片')
print('图片形状:', train_data[0][0].shape, '(通道×高×宽)')
print()

# 展示前10张图片的类别
print('===== 前10张图的标签 =====')
for i in range(10):
    img, label = train_data[i]
    print(f'第{i+1:2d}张: 数字 = {label}')
