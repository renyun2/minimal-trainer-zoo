# 使用阿里云镜像源加速构建
FROM python:3.10-slim

# 设置工作目录
WORKDIR /app

# 安装系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 配置pip使用阿里云镜像
RUN pip config set global.index-url https://mirrors.aliyun.com/pypi/simple/ && \
    pip config set install.trusted-host mirrors.aliyun.com

# 先复制requirements.txt并安装依赖（利用Docker缓存层）
COPY visualization/requirements.txt /app/visualization/requirements.txt

# 安装Python依赖
RUN pip install --no-cache-dir -r /app/visualization/requirements.txt

# 复制项目文件
COPY . /app/

# 设置环境变量
ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/tmp/huggingface
ENV TRANSFORMERS_CACHE=/tmp/transformers
ENV HF_DATASETS_CACHE=/tmp/datasets
ENV GRADIO_SERVER_NAME=0.0.0.0
ENV GRADIO_SERVER_PORT=7860

# 暴露端口
EXPOSE 7860

# 启动命令
CMD ["python", "visualization/app.py"]
