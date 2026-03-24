@echo off
REM 本地开发启动脚本

echo === AI 模型训练平台 - 本地开发启动 ===

REM 检查 Python 是否安装
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo 错误: Python 未安装，请先安装 Python
    exit /b 1
)

REM 检查 Node.js 是否安装
node --version >nul 2>&1
if %errorlevel% neq 0 (
    echo 错误: Node.js 未安装，请先安装 Node.js
    exit /b 1
)

echo.
echo [1/4] 安装后端依赖...
cd backend
if not exist venv (
    echo 创建虚拟环境...
    python -m venv venv
)

echo 激活虚拟环境并安装依赖...
call venv\Scripts\activate.bat
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/

echo.
echo [2/4] 启动后端服务...
start "Backend" cmd /k "cd /d %cd% && venv\Scripts\activate.bat && python main.py"

cd ..

echo.
echo [3/4] 安装前端依赖...
cd frontend
npm install --registry=https://registry.npmmirror.com

echo.
echo [4/4] 启动前端服务...
start "Frontend" cmd /k "cd /d %cd% && npm run dev"

echo.
echo === 服务启动中 ===
echo 后端服务: http://localhost:5000
echo 前端服务: http://localhost:5173
echo.
echo 请等待两个终端窗口启动完成后访问前端地址
pause
