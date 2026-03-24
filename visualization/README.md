# Minimal Trainer Zoo - 可视化训练平台

基于 Gradio 的 Web 可视化界面，用于管理和监控 Hugging Face Transformers 训练任务。

## 功能特性

- 🎯 **9种训练任务**: 图像分类、文本分类、因果语言模型、掩码语言模型、问答系统、Token分类、文本摘要、翻译、多选题
- 📊 **实时监控**: 训练进度、损失曲线、学习率变化
- 🎛️ **参数调整**: 支持自定义学习率、批次大小、训练轮数
- 🐳 **Docker支持**: 一键部署，使用阿里云国内镜像源加速
- 🚀 **GPU支持**: 可选GPU加速版本

## 快速开始

### 方式一: 本地运行

```bash
# 进入可视化目录
cd visualization

# 安装依赖 (使用阿里云镜像)
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/

# 启动应用
python app.py
```

访问 http://localhost:7860

### 方式二: Docker部署 (推荐)

#### CPU版本

```bash
# 构建镜像
docker-compose build

# 启动服务
docker-compose up -d

# 查看日志
docker-compose logs -f

# 停止服务
docker-compose down
```

#### GPU版本

```bash
# 确保已安装NVIDIA Docker运行时
# 参考: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html

# 构建GPU镜像
docker-compose -f docker-compose.gpu.yml build

# 启动GPU服务
docker-compose -f docker-compose.gpu.yml up -d
```

访问 http://localhost:7860

### 方式三: 手动Docker构建

```bash
# CPU版本
docker build -t minimal-trainer-zoo:latest .
docker run -p 7860:7860 -v $(pwd)/results:/app/results minimal-trainer-zoo:latest

# GPU版本
docker build -f Dockerfile.gpu -t minimal-trainer-zoo:gpu .
docker run --gpus all -p 7860:7860 -v $(pwd)/results:/app/results minimal-trainer-zoo:gpu
```

## 界面说明

### 1. 训练控制
- **任务选择**: 从9种预定义任务中选择
- **超参数设置**: 调整学习率、批次大小、训练轮数
- **开始/停止**: 控制训练任务

### 2. 实时监控
- **训练日志**: 实时显示训练输出
- **进度条**: 显示当前训练进度
- **指标图表**: 可视化损失曲线和学习率变化

### 3. 任务说明
详细的任务说明和数据集信息

### 4. 关于
项目介绍和技术栈说明

## 支持的训练任务

| 任务 | 数据集 | 模型 | 描述 |
|------|--------|------|------|
| 图像分类 | MNIST | BasicNet(CNN) | 手写数字识别 |
| 文本分类 | IMDB | DistilBERT | 情感分析 |
| 因果语言模型 | WikiText | DistilGPT2 | 自回归语言建模 |
| 掩码语言模型 | WikiText | BERT | MLM预训练 |
| 问答系统 | SQuAD | BERT | 抽取式问答 |
| Token分类 | CoNLL-2003 | BERT | 命名实体识别 |
| 文本摘要 | XSum | BART/T5 | 文本摘要生成 |
| 翻译 | WMT | mBART/T5 | 机器翻译 |
| 多选题 | SWAG | BERT/RoBERTa | 多选题回答 |

## 文件结构

```
visualization/
├── app.py              # Gradio应用主文件
├── requirements.txt    # Python依赖
└── README.md          # 本文档

Dockerfile              # CPU版本Dockerfile
Dockerfile.gpu          # GPU版本Dockerfile
docker-compose.yml      # CPU版本Compose配置
docker-compose.gpu.yml  # GPU版本Compose配置
```

## 阿里云镜像源配置

本项目已配置阿里云镜像源加速:

- **APT源**: `mirrors.aliyun.com`
- **PyPI源**: `https://mirrors.aliyun.com/pypi/simple/`

如需更换其他镜像源，请修改:
- `Dockerfile` 和 `Dockerfile.gpu` 中的 `sed` 命令
- `docker-compose.yml` 中的 `PIP_INDEX_URL` 环境变量

## 注意事项

1. **首次运行**: 首次运行会下载预训练模型和数据集，可能需要较长时间
2. **磁盘空间**: 建议预留至少 10GB 磁盘空间用于缓存
3. **内存需求**: 建议至少 8GB 内存
4. **GPU支持**: GPU版本需要 NVIDIA Docker 运行时和 CUDA 兼容的显卡

## 故障排除

### 端口被占用
```bash
# 修改 docker-compose.yml 中的端口映射
ports:
  - "8080:7860"  # 将主机8080端口映射到容器7860端口
```

### 内存不足
```bash
# 在 docker-compose.yml 中添加内存限制
deploy:
  resources:
    limits:
      memory: 8G
```

### 模型下载慢
检查阿里云镜像源配置是否正确，或手动下载模型到缓存目录:
```bash
mkdir -p ~/.cache/huggingface
docker run -v ~/.cache/huggingface:/tmp/huggingface minimal-trainer-zoo:latest
```

## 开发计划

- [ ] 添加更多可视化图表
- [ ] 支持自定义数据集上传
- [ ] 添加模型对比功能
- [ ] 支持分布式训练监控
- [ ] 添加训练历史记录

## 许可证

Apache 2.0
