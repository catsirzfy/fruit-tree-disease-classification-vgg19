# 果树病虫害识别系统 —— 基于 VGG19 迁移学习

使用预训练 VGG19 卷积神经网络，通过迁移学习对果树叶片病虫害进行分类识别，包含完整的训练代码与 MATLAB App Designer 交互界面。

## 项目结构

```
果树病虫害识别/
├── VGG19模型代码/          # 模型训练与测试
│   ├── ATrainVGG19.m       # VGG19 迁移学习训练脚本
│   ├── BConfusionChart.mlx # 混淆矩阵可视化
│   ├── CTestCode.m         # 单张图片测试脚本
│   ├── labelname.xlsx      # 病害类别标签（果树/病害/严重程度）
│   └── trainedNet.mat      # 训练好的模型权重（Git LFS）
├── APP设计/                # MATLAB App Designer 交互界面
│   ├── APP.mlapp           # App 界面工程文件
│   ├── DealCode.m          # 后端识别逻辑
│   ├── labelname.xlsx      # 标签映射
│   ├── logo.jpg            # App Logo
│   ├── trainedNet.mat      # 模型权重（Git LFS）
│   └── 测试集/              # 各类别测试样本
└── README.md
```

## 技术方案

| 项目 | 说明 |
|------|------|
| 模型 | VGG19（ImageNet 预训练权重） |
| 方法 | 迁移学习，冻结卷积层，替换全连接层 |
| 输入 | 224×224×3 果树叶片图像 |
| 输出 | 9 分类：果树种类 + 病害名称 + 严重程度 |
| 框架 | MATLAB Deep Learning Toolbox |
| 优化器 | SGDM, batch_size=4, lr=1e-4 |
| 数据划分 | 80% 训练 / 20% 验证 |

## 快速开始

### 环境要求

- MATLAB R2020b+
- Deep Learning Toolbox
- Computer Vision Toolbox

### 训练模型

1. 准备数据集，按类别放入 `训练集/` 子文件夹
2. 准备预训练参数文件 `params_*.mat`
3. 运行 `ATrainVGG19.m`

### 识别单张图片

```matlab
run('CTestCode.m')
% 在弹出的文件选择框中选取叶片图片
```

### 启动 App

在 MATLAB 中打开 `APP设计/APP.mlapp`，点击 Run。

## 模型文件说明

`trainedNet.mat` 文件通过 Git LFS 管理（约 496 MB）。克隆后需安装 [Git LFS](https://git-lfs.com/) 才能正确拉取：

```bash
git lfs install
git lfs pull
```
