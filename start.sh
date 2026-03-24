#!/bin/bash
# 启动脚本

echo "=== AI 模型训练平台启动脚本 ==="

# 检查 Docker 是否安装
if ! command -v docker &> /dev/null; then
    echo "错误: Docker 未安装，请先安装 Docker"
    exit 1
fi

# 检查 Docker Compose 是否安装
if ! command -v docker-compose &> /dev/null; then
    echo "错误: Docker Compose 未安装，请先安装 Docker Compose"
    exit 1
fi

echo "正在启动服务..."
docker-compose up --build -d

echo "服务启动完成！"
echo "前端访问地址: http://localhost"
echo "后端API地址: http://localhost:5000"
