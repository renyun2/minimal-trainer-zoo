import gradio as gr
import threading
import queue
import sys
import os
import torch
from io import StringIO
from contextlib import redirect_stdout, redirect_stderr

TASK_CONFIGS = {
    "causal_language_modeling": {
        "name": "因果语言建模",
        "description": "使用 distilgpt2 进行文本生成任务训练",
        "model": "distilgpt2",
        "dataset": "wikitext",
        "dataset_config": "wikitext-2-raw-v1",
        "default_text": "Somatic hypermutation allows the immune system to",
        "script": "causal_language_modeling.py"
    },
    "masked_language_modeling": {
        "name": "掩码语言建模",
        "description": "使用 distilroberta-base 进行掩码填充任务训练",
        "model": "distilroberta-base",
        "dataset": "wikitext",
        "dataset_config": "wikitext-2-raw-v1",
        "default_text": "The Milky Way is a <mask> galaxy.",
        "script": "masked_language_modeling.py"
    },
    "sequence_classification": {
        "name": "序列分类",
        "description": "使用 distilbert-base-uncased 进行IMDB情感分类训练",
        "model": "distilbert-base-uncased",
        "dataset": "imdb",
        "dataset_config": None,
        "default_text": "This was a masterpiece. Not completely faithful to the books, but enthralling from beginning to end.",
        "script": "sequence_classification.py"
    },
    "token_classification": {
        "name": "词元分类",
        "description": "使用 distilbert-base-uncased 进行命名实体识别训练",
        "model": "distilbert-base-uncased",
        "dataset": "conll2003",
        "dataset_config": None,
        "default_text": "My name is Wolfgang and I live in Berlin.",
        "script": "token_classification.py"
    },
    "question_answering": {
        "name": "问答系统",
        "description": "使用 distilbert-base-uncased 进行问答任务训练",
        "model": "distilbert-base-uncased",
        "dataset": "squad",
        "dataset_config": None,
        "default_text": "Context: My name is Wolfgang and I live in Berlin.\nQuestion: Where do I live?",
        "script": "question_answering.py"
    },
    "summarization": {
        "name": "文本摘要",
        "description": "使用 t5-small 进行文本摘要任务训练",
        "model": "t5-small",
        "dataset": "billsum",
        "dataset_config": None,
        "default_text": "The tower is 324 metres (1,063 ft) tall, about the same height as an 81-storey building.",
        "script": "summarization.py"
    },
    "translation": {
        "name": "机器翻译",
        "description": "使用 t5-small 进行英法翻译任务训练",
        "model": "t5-small",
        "dataset": "opus_books",
        "dataset_config": "en-fr",
        "default_text": "translate English to French: The house is wonderful.",
        "script": "translation.py"
    },
    "multiple_choice": {
        "name": "多项选择",
        "description": "使用 bert-base-uncased 进行多项选择任务训练",
        "model": "bert-base-uncased",
        "dataset": "swag",
        "dataset_config": None,
        "default_text": "Context: The house is wonderful.\nQuestion: What do you think?\nChoices: Great, Bad, Okay, Terrible",
        "script": "multiple_choice.py"
    },
    "image_classification": {
        "name": "图像分类",
        "description": "使用 google/vit-base-patch16-224 进行图像分类训练",
        "model": "google/vit-base-patch16-224",
        "dataset": "beans",
        "dataset_config": None,
        "default_text": "Upload an image for classification",
        "script": "image_classification.py"
    }
}

class OutputCapture:
    def __init__(self):
        self.outputs = queue.Queue()
        self.running = False
        
    def write(self, text):
        if text.strip():
            self.outputs.put(text)
        return len(text)
    
    def flush(self):
        pass
    
    def get_output(self):
        outputs = []
        while not self.outputs.empty():
            outputs.append(self.outputs.get())
        return "".join(outputs)

output_capture = OutputCapture()
training_thread = None
training_status = {"running": False, "task": None}

def run_training(task_name, learning_rate, batch_size, epochs, max_steps, output_dir, progress_callback=None):
    global training_status
    training_status["running"] = True
    training_status["task"] = task_name
    
    config = TASK_CONFIGS[task_name]
    
    try:
        if task_name == "causal_language_modeling":
            from causal_language_modeling import run_causal_lm_training
            run_causal_lm_training(
                learning_rate=learning_rate,
                batch_size=batch_size,
                epochs=epochs,
                output_dir=output_dir,
                output_capture=output_capture
            )
        elif task_name == "masked_language_modeling":
            from masked_language_modeling import run_masked_lm_training
            run_masked_lm_training(
                learning_rate=learning_rate,
                batch_size=batch_size,
                epochs=epochs,
                output_dir=output_dir,
                output_capture=output_capture
            )
        elif task_name == "sequence_classification":
            from sequence_classification import run_sequence_classification_training
            run_sequence_classification_training(
                learning_rate=learning_rate,
                batch_size=batch_size,
                max_steps=max_steps,
                output_dir=output_dir,
                output_capture=output_capture
            )
        else:
            output_capture.write(f"任务 {task_name} 的训练功能正在开发中...\n")
            
    except Exception as e:
        output_capture.write(f"训练出错: {str(e)}\n")
    finally:
        training_status["running"] = False
        training_status["task"] = None

def start_training(task_name, learning_rate, batch_size, epochs, max_steps, output_dir):
    global training_thread, output_capture
    
    if training_status["running"]:
        return "已有训练任务正在运行，请等待完成或刷新页面重置状态。", ""
    
    output_capture = OutputCapture()
    
    training_thread = threading.Thread(
        target=run_training,
        args=(task_name, learning_rate, batch_size, epochs, max_steps, output_dir)
    )
    training_thread.daemon = True
    training_thread.start()
    
    return f"训练任务 '{TASK_CONFIGS[task_name]['name']}' 已启动！", ""

def check_training_status():
    global output_capture
    output = output_capture.get_output()
    status = "运行中" if training_status["running"] else "已完成/空闲"
    current_task = training_status.get("task", "无")
    if current_task and current_task in TASK_CONFIGS:
        current_task = TASK_CONFIGS[current_task]["name"]
    return output, f"状态: {status}\n当前任务: {current_task}"

def run_inference(task_name, text, model_path=None):
    try:
        config = TASK_CONFIGS[task_name]
        output_capture.write(f"正在加载模型 {config['model']}...\n")
        
        if task_name == "causal_language_modeling":
            from transformers import AutoModelForCausalLM, AutoTokenizer
            model_path = model_path or config["model"]
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            model = AutoModelForCausalLM.from_pretrained(model_path)
            
            if torch.cuda.is_available():
                model = model.to("cuda")
                inputs = tokenizer(text, return_tensors="pt").to("cuda")
            else:
                inputs = tokenizer(text, return_tensors="pt")
            
            model.eval()
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=100, do_sample=True, top_k=50, top_p=0.95)
            
            result = tokenizer.decode(outputs[0], skip_special_tokens=True)
            return f"生成结果:\n{result}"
            
        elif task_name == "masked_language_modeling":
            from transformers import AutoModelForMaskedLM, AutoTokenizer
            model_path = model_path or config["model"]
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            model = AutoModelForMaskedLM.from_pretrained(model_path)
            
            if torch.cuda.is_available():
                model = model.to("cuda")
                inputs = tokenizer(text, return_tensors="pt").to("cuda")
            else:
                inputs = tokenizer(text, return_tensors="pt")
            
            model.eval()
            with torch.no_grad():
                logits = model(**inputs).logits
            
            mask_token_index = torch.where(inputs["input_ids"] == tokenizer.mask_token_id)[1]
            mask_token_logits = logits[0, mask_token_index, :]
            top_3_tokens = torch.topk(mask_token_logits, 3, dim=1).indices[0].tolist()
            
            results = []
            for token in top_3_tokens:
                results.append(text.replace(tokenizer.mask_token, tokenizer.decode([token])))
            return f"预测结果:\n" + "\n".join(results)
            
        elif task_name == "sequence_classification":
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            model_path = model_path or config["model"]
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=2)
            
            id2label = {0: "NEGATIVE", 1: "POSITIVE"}
            
            if torch.cuda.is_available():
                model = model.to("cuda")
                inputs = tokenizer(text, return_tensors="pt").to("cuda")
            else:
                inputs = tokenizer(text, return_tensors="pt")
            
            model.eval()
            with torch.no_grad():
                logits = model(**inputs).logits
            
            predicted_class = logits.argmax().item()
            return f"分类结果: {id2label[predicted_class]}"
            
        else:
            return f"任务 {config['name']} 的推理功能正在开发中..."
            
    except Exception as e:
        return f"推理出错: {str(e)}"

def get_task_info(task_name):
    config = TASK_CONFIGS[task_name]
    info = f"## {config['name']}\n\n"
    info += f"**描述**: {config['description']}\n\n"
    info += f"**模型**: {config['model']}\n\n"
    info += f"**数据集**: {config['dataset']}"
    if config['dataset_config']:
        info += f" ({config['dataset_config']})"
    info += f"\n\n**示例输入**: `{config['default_text']}`"
    return info

def create_interface():
    with gr.Blocks(title="GLM 训练可视化测试平台") as demo:
        gr.Markdown("# 🤗 GLM 训练可视化测试平台")
        gr.Markdown("基于 Hugging Face Transformers 的最小化训练示例，支持多种NLP任务的可视化训练和测试。")
        
        with gr.Tabs():
            with gr.TabItem("🎯 任务选择"):
                task_dropdown = gr.Dropdown(
                    choices=list(TASK_CONFIGS.keys()),
                    value="causal_language_modeling",
                    label="选择训练任务",
                    info="选择要进行的NLP任务类型"
                )
                task_info = gr.Markdown()
                task_dropdown.change(get_task_info, inputs=[task_dropdown], outputs=[task_info])
                
            with gr.TabItem("⚙️ 训练配置"):
                with gr.Row():
                    with gr.Column():
                        learning_rate = gr.Slider(
                            minimum=1e-6, maximum=1e-3, value=2e-5, step=1e-6,
                            label="学习率", info="调整训练学习率"
                        )
                        batch_size = gr.Slider(
                            minimum=1, maximum=64, value=8, step=1,
                            label="批次大小", info="每个批次的样本数量"
                        )
                    with gr.Column():
                        epochs = gr.Slider(
                            minimum=1, maximum=10, value=2, step=1,
                            label="训练轮数", info="完整遍历数据集的次数"
                        )
                        max_steps = gr.Slider(
                            minimum=1, maximum=1000, value=100, step=1,
                            label="最大步数", info="最大训练步数（部分任务使用）"
                        )
                output_dir = gr.Textbox(
                    value="results/training",
                    label="输出目录",
                    info="模型权重保存路径"
                )
                
                with gr.Row():
                    start_btn = gr.Button("🚀 开始训练", variant="primary")
                    refresh_btn = gr.Button("🔄 刷新状态", variant="secondary")
                
                status_output = gr.Textbox(
                    label="训练状态",
                    value="状态: 空闲\n当前任务: 无",
                    interactive=False
                )
                
            with gr.TabItem("📊 训练日志"):
                log_output = gr.Textbox(
                    label="训练输出日志",
                    lines=20,
                    interactive=False
                )
                auto_refresh = gr.Checkbox(
                    label="自动刷新日志",
                    value=True
                )
                refresh_log_btn = gr.Button("📥 获取最新日志")
                
            with gr.TabItem("🔮 推理测试"):
                gr.Markdown("### 模型推理测试")
                inference_task = gr.Dropdown(
                    choices=list(TASK_CONFIGS.keys()),
                    value="causal_language_modeling",
                    label="选择任务类型"
                )
                model_path_input = gr.Textbox(
                    label="模型路径（可选）",
                    placeholder="留空使用预训练模型，或输入本地模型路径",
                    value=""
                )
                inference_text = gr.Textbox(
                    label="输入文本",
                    lines=3,
                    placeholder="输入要测试的文本..."
                )
                inference_btn = gr.Button("🧪 运行推理", variant="primary")
                inference_result = gr.Textbox(
                    label="推理结果",
                    lines=5,
                    interactive=False
                )
                
                inference_task.change(
                    lambda task: TASK_CONFIGS[task]["default_text"],
                    inputs=[inference_task],
                    outputs=[inference_text]
                )
        
        start_btn.click(
            start_training,
            inputs=[task_dropdown, learning_rate, batch_size, epochs, max_steps, output_dir],
            outputs=[status_output, log_output]
        )
        
        refresh_btn.click(
            check_training_status,
            outputs=[log_output, status_output]
        )
        
        refresh_log_btn.click(
            check_training_status,
            outputs=[log_output, status_output]
        )
        
        inference_btn.click(
            run_inference,
            inputs=[inference_task, inference_text, model_path_input],
            outputs=[inference_result]
        )
        
        demo.load(get_task_info, inputs=[task_dropdown], outputs=[task_info])
        demo.load(lambda: TASK_CONFIGS["causal_language_modeling"]["default_text"], outputs=[inference_text])
        
    return demo

if __name__ == "__main__":
    demo = create_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )
