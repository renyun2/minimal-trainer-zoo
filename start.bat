@echo off
REM Windows 启动脚本

echo === AI 模型训练平台启动脚本 ===

REM 检查 Docker 是否安装
docker --version >nul 2>&1
if %errorlevel% neq 0 (
    echo 错误: Docker 未安装，请先安装 Docker
    exit /b 1
)

REM 检查 Docker Compose 是否安装
docker-compose --version >nul 2>&1
if %errorlevel% neq 0 (
    echo 错误: Docker Compose 未安装，请先安装 Docker Compose
    exit /b 1
)

echo 正在启动服务...
docker-compose up --build -d

echo 服务启动完成！
echo 前端访问地址: http://localhost
echo 后端API地址: http://localhost:5000
