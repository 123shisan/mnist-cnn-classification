# MNIST 手写数字识别

用 CNN（卷积神经网络）识别手写数字的入门深度学习项目。

## 项目结构

```
mnist/
├── data/                  # MNIST 数据集（自动下载）
├── step1_download.py      # 第一步：下载数据
├── step2_dataloader.py    # 第二步：数据加载器 + 可视化
├── step3_cnn.py           # 第三步：搭建CNN网络
├── step4_train.py         # 第四步：训练模型
├── step5_save.py          # 第五步：训练最终模型并保存
├── predict.py             # 识别演示：识别手写数字
├── model.pth              # 训练好的模型权重
├── sample_images.png      # 数据可视化示例
└── predict_demo.png       # 识别效果演示
```

## 快速开始

```bash
# 1. 安装依赖
pip install torch torchvision matplotlib

# 2. 训练并保存模型
python step5_save.py

# 3. 识别演示
python predict.py
```

## 模型与结果

- **模型**：SimpleCNN（2层卷积 + 2层池化 + 2层全连接）
- **准确率**：测试集 **98.99%**（10000张未见过的手写数字图）
- **训练**：Adam优化器 + 交叉熵损失，5轮

### 网络结构

```
输入(28×28)
→ Conv1(1→32) + ReLU + MaxPool → 14×14
→ Conv2(32→64) + ReLU + MaxPool → 7×7
→ Flatten(3136) → FC1(128) + ReLU
→ FC2(10) → 输出0-9的分数
```

## 核心知识点

- **CNN三步走**：卷积提取特征 → 池化压缩抗变形 → 全连接综合判断
- **训练流程**：前向传播 → 算损失 → 反向传播 → 更新权重
- **损失函数**：交叉熵，衡量预测与答案的差距
- **优化器**：Adam，每个权重按梯度自适应调整步长
- **数据加载器**：分批喂数据（batch_size=64）
- **评估**：model.eval() + torch.no_grad()

## 对比第一个项目

| | 泰坦尼克 | MNIST |
|---|---|---|
| 数据类型 | 表格 | 图片 |
| 模型 | 逻辑回归 | CNN |
| 框架 | scikit-learn | PyTorch |
| 准确率 | 73.3% | 98.99% |
