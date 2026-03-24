import os
import sys
import json
import time
import threading
import subprocess
from datetime import datetime
from pathlib import Path

import gradio as gr
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.append(str(Path(__file__).parent.parent))

TRAINING_STATUS = {
    "is_training": False,
    "current_task": None,
    "progress": 0,
    "logs": [],
    "metrics": {"train_loss": [], "eval_loss": [], "learning_rate": [], "steps": []},
    "start_time": None,
}

AVAILABLE_TASKS = {
    "图像分类 (MNIST)": {
        "script": "image_classification.py",
        "description": "使用卷积神经网络训练MNIST手写数字识别模型",
        "params": {
            "learning_rate": 5e-4,
            "batch_size": 64,
            "epochs": 2,
        }
    },
    "文本分类 (IMDB)": {
        "script": "sequence_classification.py",
        "description": "使用DistilBERT训练情感分析模型",
        "params": {
            "learning_rate": 2e-5,
            "batch_size": 32,
            "max_steps": 100,
        }
    },
    "因果语言模型 (WikiText)": {
        "script": "causal_language_modeling.py",
        "description": "使用DistilGPT2训练因果语言模型",
        "params": {
            "learning_rate": 2e-5,
            "batch_size": 8,
            "epochs": 2,
        }
    },
    "掩码语言模型": {
        "script": "masked_language_modeling.py",
        "description": "训练掩码语言模型(MLM)",
        "params": {
            "learning_rate": 2e-5,
            "batch_size": 16,
            "epochs": 2,
        }
    },
    "问答系统": {
        "script": "question_answering.py",
        "description": "训练抽取式问答模型",
        "params": {
            "learning_rate": 2e-5,
            "batch_size": 16,
            "epochs": 2,
        }
    },
    "Token分类": {
        "script": "token_classification.py",
        "description": "训练命名实体识别(NER)模型",
        "params": {
            "learning_rate": 2e-5,
            "batch_size": 16,
            "epochs": 2,
        }
    },
    "文本摘要": {
        "script": "summarization.py",
        "description": "训练文本摘要生成模型",
        "params": {
            "learning_rate": 2e-5,
            "batch_size": 8,
            "epochs": 2,
        }
    },
    "翻译": {
        "script": "translation.py",
        "description": "训练机器翻译模型",
        "params": {
            "learning_rate": 2e-5,
            "batch_size": 8,
            "epochs": 2,
        }
    },
    "多选题": {
        "script": "multiple_choice.py",
        "description": "训练多选题问答模型",
        "params": {
            "learning_rate": 2e-5,
            "batch_size": 16,
            "epochs": 2,
        }
    },
}


def get_task_info(task_name):
    """获取任务信息"""
    if task_name not in AVAILABLE_TASKS:
        return "请选择有效的任务"
    task = AVAILABLE_TASKS[task_name]
    info = f"""
### {task_name}

**描述**: {task['description']}

**默认参数**:
- 学习率: {task['params']['learning_rate']}
- 批次大小: {task['params']['batch_size']}
- {'训练轮数' if 'epochs' in task['params'] else '最大步数'}: {task['params'].get('epochs', task['params'].get('max_steps'))}
"""
    return info


def update_params(task_name, learning_rate, batch_size, epochs_or_steps):
    """更新任务参数"""
    if task_name not in AVAILABLE_TASKS:
        return gr.update()
    
    task = AVAILABLE_TASKS[task_name]
    task["params"]["learning_rate"] = learning_rate
    task["params"]["batch_size"] = int(batch_size)
    
    if "epochs" in task["params"]:
        task["params"]["epochs"] = int(epochs_or_steps)
    else:
        task["params"]["max_steps"] = int(epochs_or_steps)
    
    return get_task_info(task_name)


def parse_log_line(line):
    """解析训练日志行"""
    metrics = {}
    
    if "loss" in line.lower():
        try:
            if "train_loss" in line or "loss=" in line:
                parts = line.split()
                for part in parts:
                    if "loss=" in part or "loss =" in part:
                        val = part.split("=")[-1].strip()
                        metrics["train_loss"] = float(val)
            if "eval_loss" in line:
                parts = line.split()
                for part in parts:
                    if "eval_loss=" in part or "eval_loss =" in part:
                        val = part.split("=")[-1].strip()
                        metrics["eval_loss"] = float(val)
        except:
            pass
    
    if "learning_rate" in line.lower():
        try:
            parts = line.split()
            for part in parts:
                if "learning_rate=" in part or "learning_rate =" in part:
                    val = part.split("=")[-1].strip()
                    metrics["learning_rate"] = float(val)
        except:
            pass
    
    if "step" in line.lower():
        try:
            import re
            match = re.search(r'step\s*=\s*(\d+)', line, re.IGNORECASE)
            if match:
                metrics["step"] = int(match.group(1))
        except:
            pass
    
    return metrics


def training_worker(task_name, output_dir):
    """训练工作线程"""
    global TRAINING_STATUS
    
    if task_name not in AVAILABLE_TASKS:
        TRAINING_STATUS["logs"].append(f"错误: 未知任务 {task_name}")
        TRAINING_STATUS["is_training"] = False
        return
    
    task = AVAILABLE_TASKS[task_name]
    script_path = Path(__file__).parent.parent / task["script"]
    
    if not script_path.exists():
        TRAINING_STATUS["logs"].append(f"错误: 找不到脚本 {script_path}")
        TRAINING_STATUS["is_training"] = False
        return
    
    TRAINING_STATUS["logs"].append(f"开始训练任务: {task_name}")
    TRAINING_STATUS["logs"].append(f"使用脚本: {script_path}")
    TRAINING_STATUS["start_time"] = datetime.now()
    
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HOME"] = "/tmp/huggingface"
    env["TRANSFORMERS_CACHE"] = "/tmp/transformers"
    
    try:
        process = subprocess.Popen(
            [sys.executable, str(script_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1,
            env=env,
            cwd=str(Path(__file__).parent.parent)
        )
        
        step_count = 0
        for line in process.stdout:
            line = line.strip()
            if line:
                TRAINING_STATUS["logs"].append(line)
                
                metrics = parse_log_line(line)
                if metrics:
                    if "step" in metrics:
                        step_count = metrics["step"]
                        TRAINING_STATUS["metrics"]["steps"].append(step_count)
                    if "train_loss" in metrics:
                        TRAINING_STATUS["metrics"]["train_loss"].append(metrics["train_loss"])
                    if "eval_loss" in metrics:
                        TRAINING_STATUS["metrics"]["eval_loss"].append(metrics["eval_loss"])
                    if "learning_rate" in metrics:
                        TRAINING_STATUS["metrics"]["learning_rate"].append(metrics["learning_rate"])
                
                TRAINING_STATUS["progress"] = min(100, step_count)
        
        process.wait()
        
        if process.returncode == 0:
            TRAINING_STATUS["logs"].append(f"训练完成!")
            TRAINING_STATUS["progress"] = 100
        else:
            TRAINING_STATUS["logs"].append(f"训练失败，返回码: {process.returncode}")
    
    except Exception as e:
        TRAINING_STATUS["logs"].append(f"训练异常: {str(e)}")
    
    finally:
        TRAINING_STATUS["is_training"] = False
        TRAINING_STATUS["current_task"] = None


def start_training(task_name, learning_rate, batch_size, epochs_or_steps, output_dir):
    """开始训练"""
    global TRAINING_STATUS
    
    if TRAINING_STATUS["is_training"]:
        return "已有训练任务在运行，请先停止", ""
    
    if not task_name:
        return "请选择要训练的任务", ""
    
    update_params(task_name, learning_rate, batch_size, epochs_or_steps)
    
    TRAINING_STATUS["is_training"] = True
    TRAINING_STATUS["current_task"] = task_name
    TRAINING_STATUS["progress"] = 0
    TRAINING_STATUS["logs"] = []
    TRAINING_STATUS["metrics"] = {"train_loss": [], "eval_loss": [], "learning_rate": [], "steps": []}
    
    thread = threading.Thread(
        target=training_worker,
        args=(task_name, output_dir)
    )
    thread.daemon = True
    thread.start()
    
    return f"已开始训练: {task_name}", ""


def stop_training():
    """停止训练"""
    global TRAINING_STATUS
    
    if not TRAINING_STATUS["is_training"]:
        return "没有正在运行的训练任务"
    
    TRAINING_STATUS["is_training"] = False
    TRAINING_STATUS["logs"].append("用户请求停止训练")
    
    return "已请求停止训练"


def get_logs():
    """获取最新日志"""
    return "\n".join(TRAINING_STATUS["logs"][-100:])


def get_progress():
    """获取训练进度"""
    return TRAINING_STATUS["progress"]


def get_status():
    """获取训练状态"""
    if TRAINING_STATUS["is_training"]:
        elapsed = ""
        if TRAINING_STATUS["start_time"]:
            delta = datetime.now() - TRAINING_STATUS["start_time"]
            elapsed = f" (已运行: {delta.seconds // 60}分{delta.seconds % 60}秒)"
        return f"🟢 训练中: {TRAINING_STATUS['current_task']}{elapsed}"
    return "⚪ 空闲"


def create_metrics_plot():
    """创建指标图表"""
    metrics = TRAINING_STATUS["metrics"]
    
    if not metrics["steps"]:
        fig = go.Figure()
        fig.update_layout(
            title="等待训练数据...",
            xaxis_title="Step",
            yaxis_title="Value",
            height=400
        )
        return fig
    
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=("Loss", "Learning Rate"),
        vertical_spacing=0.15
    )
    
    steps = metrics["steps"]
    
    if metrics["train_loss"]:
        train_steps = steps[:len(metrics["train_loss"])]
        fig.add_trace(
            go.Scatter(x=train_steps, y=metrics["train_loss"],
                      mode='lines', name='Train Loss',
                      line=dict(color='blue')),
            row=1, col=1
        )
    
    if metrics["eval_loss"]:
        eval_steps = steps[:len(metrics["eval_loss"])]
        fig.add_trace(
            go.Scatter(x=eval_steps, y=metrics["eval_loss"],
                      mode='lines', name='Eval Loss',
                      line=dict(color='red')),
            row=1, col=1
        )
    
    if metrics["learning_rate"]:
        lr_steps = steps[:len(metrics["learning_rate"])]
        fig.add_trace(
            go.Scatter(x=lr_steps, y=metrics["learning_rate"],
                      mode='lines', name='Learning Rate',
                      line=dict(color='green')),
            row=2, col=1
        )
    
    fig.update_layout(
        height=600,
        showlegend=True,
        title_text="训练指标实时监控"
    )
    
    return fig


def refresh_dashboard():
    """刷新仪表板"""
    return (
        get_status(),
        get_logs(),
        TRAINING_STATUS["progress"],
        create_metrics_plot()
    )


def create_ui():
    """创建Gradio界面"""
    with gr.Blocks(title="Minimal Trainer Zoo - 可视化训练平台") as demo:
        gr.Markdown("""
        # 🚀 Minimal Trainer Zoo - 可视化训练平台
        
        基于 Hugging Face Transformers 的最小化训练示例集合可视化界面。
        支持多种NLP和CV任务的训练和实时监控。
        """)
        
        with gr.Tab("训练控制"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 任务选择")
                    task_dropdown = gr.Dropdown(
                        choices=list(AVAILABLE_TASKS.keys()),
                        label="选择训练任务",
                        value=list(AVAILABLE_TASKS.keys())[0]
                    )
                    
                    task_info = gr.Markdown(get_task_info(list(AVAILABLE_TASKS.keys())[0]))
                    
                    task_dropdown.change(
                        fn=get_task_info,
                        inputs=task_dropdown,
                        outputs=task_info
                    )
                
                with gr.Column(scale=1):
                    gr.Markdown("### 超参数设置")
                    learning_rate = gr.Number(
                        value=2e-5,
                        label="学习率 (Learning Rate)",
                        minimum=1e-6,
                        maximum=1e-3,
                        step=1e-6
                    )
                    batch_size = gr.Slider(
                        minimum=1,
                        maximum=128,
                        value=32,
                        step=1,
                        label="批次大小 (Batch Size)"
                    )
                    epochs_or_steps = gr.Number(
                        value=2,
                        label="训练轮数 / 最大步数",
                        minimum=1,
                        maximum=100
                    )
                    output_dir = gr.Textbox(
                        value="./results",
                        label="输出目录"
                    )
            
            with gr.Row():
                start_btn = gr.Button("🚀 开始训练", variant="primary", size="lg")
                stop_btn = gr.Button("⏹️ 停止训练", variant="stop", size="lg")
            
            status_text = gr.Textbox(
                label="训练状态",
                value=get_status(),
                interactive=False
            )
            
            result_text = gr.Textbox(
                label="结果",
                interactive=False
            )
        
        with gr.Tab("实时监控"):
            with gr.Row():
                with gr.Column(scale=2):
                    log_output = gr.Textbox(
                        label="训练日志",
                        lines=20,
                        max_lines=20,
                        autoscroll=True,
                        interactive=False
                    )
                
                with gr.Column(scale=1):
                    progress_bar = gr.Slider(
                        minimum=0,
                        maximum=100,
                        value=0,
                        label="训练进度",
                        interactive=False
                    )
                    refresh_btn = gr.Button("🔄 刷新数据")
            
            with gr.Row():
                metrics_plot = gr.Plot(label="训练指标")
        
        with gr.Tab("任务说明"):
            gr.Markdown("""
            ## 可用任务说明
            
            ### 1. 图像分类 (MNIST)
            使用卷积神经网络(CNN)训练MNIST手写数字识别模型。
            - 数据集: MNIST (70,000张28x28手写数字图片)
            - 模型: 自定义CNN (BasicNet)
            - 类别: 0-9 共10个数字类别
            
            ### 2. 文本分类 (IMDB)
            使用DistilBERT训练情感分析模型。
            - 数据集: IMDB电影评论 (50,000条评论)
            - 模型: DistilBERT-base-uncased
            - 任务: 二分类 (正面/负面情感)
            
            ### 3. 因果语言模型 (WikiText)
            使用DistilGPT2训练因果语言模型。
            - 数据集: WikiText-2
            - 模型: DistilGPT2
            - 任务: 自回归语言建模
            
            ### 4. 掩码语言模型
            训练掩码语言模型(MLM)，类似于BERT的预训练。
            - 数据集: WikiText
            - 任务: 预测被掩码的token
            
            ### 5. 问答系统
            训练抽取式问答模型。
            - 数据集: SQuAD
            - 任务: 从上下文中抽取答案
            
            ### 6. Token分类
            训练命名实体识别(NER)模型。
            - 数据集: CoNLL-2003
            - 任务: 识别文本中的命名实体
            
            ### 7. 文本摘要
            训练文本摘要生成模型。
            - 数据集: XSum / CNN/DailyMail
            - 任务: 生成文本摘要
            
            ### 8. 翻译
            训练机器翻译模型。
            - 数据集: WMT / OPUS
            - 任务: 机器翻译
            
            ### 9. 多选题
            训练多选题问答模型。
            - 数据集: SWAG / RACE
            - 任务: 多选题回答
            """)
        
        with gr.Tab("关于"):
            gr.Markdown("""
            ## 关于 Minimal Trainer Zoo
            
            这是一个基于 [Hugging Face Transformers](https://huggingface.co/docs/transformers/) 的最小化训练示例集合。
            
            ### 特点
            - 📝 代码简洁，每行脚本少于150行
            - ⚡ 可在10分钟内完成训练
            - 🎯 专注于可读性和可学习性
            - 🔧 基于 Trainer API，易于修改
            
            ### 技术栈
            - [Transformers](https://huggingface.co/docs/transformers/) - 预训练模型和训练框架
            - [Datasets](https://huggingface.co/docs/datasets/) - 数据集加载和处理
            - [Evaluate](https://huggingface.co/docs/evaluate/) - 模型评估指标
            - [Gradio](https://gradio.app/) - 可视化界面
            
            ### 开源协议
            本项目遵循 Apache 2.0 开源协议。
            
            ### 相关链接
            - [GitHub 仓库](https://github.com/muellerzr/minimal-trainer-zoo)
            - [Transformers 文档](https://hf.co/docs/transformers/)
            - [Hugging Face Hub](https://huggingface.co/)
            """)
        
        # 事件绑定
        start_btn.click(
            fn=start_training,
            inputs=[task_dropdown, learning_rate, batch_size, epochs_or_steps, output_dir],
            outputs=[result_text, status_text]
        )
        
        stop_btn.click(
            fn=stop_training,
            outputs=result_text
        )
        
        refresh_btn.click(
            fn=refresh_dashboard,
            outputs=[status_text, log_output, progress_bar, metrics_plot]
        )
        
        # 自动刷新 - 使用gr.Timer替代every参数
        timer = gr.Timer(value=2.0, active=True)
        timer.tick(
            fn=refresh_dashboard,
            outputs=[status_text, log_output, progress_bar, metrics_plot]
        )
    
    return demo


if __name__ == "__main__":
    demo = create_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        theme=gr.themes.Soft()
    )
