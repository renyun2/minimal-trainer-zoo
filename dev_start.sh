#!/bin/bash
# 本地开发启动脚本

echo "=== AI 模型训练平台 - 本地开发启动 ==="

# 检查 Python 是否安装
if ! command -v python3 &> /dev/null; then
    echo "错误: Python 未安装，请先安装 Python"
    exit 1
fi

# 检查 Node.js 是否安装
if ! command -v node &> /dev/null; then
    echo "错误: Node.js 未安装，请先安装 Node.js"
    exit 1
fi

echo ""
echo "[1/4] 安装后端依赖..."
cd backend
if [ ! -d "venv" ]; then
    echo "创建虚拟环境..."
    python3 -m venv venv
fi

echo "激活虚拟环境并安装依赖..."
source venv/bin/activate
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/

echo ""
echo "[2/4] 启动后端服务..."
python main.py &
BACKEND_PID=$!

cd ..

echo ""
echo "[3/4] 安装前端依赖..."
cd frontend
npm install --registry=https://registry.npmmirror.com

echo ""
echo "[4/4] 启动前端服务..."
npm run dev &
FRONTEND_PID=$!

echo ""
echo "=== 服务启动中 ==="
echo "后端服务: http://localhost:5000"
echo "前端服务: http://localhost:5173"
echo ""
echo "按 Ctrl+C 停止所有服务"

wait $FRONTEND_PID $BACKEND_PID
