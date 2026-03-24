import evaluate
import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

model_name = "distilbert-base-uncased"
dataset_name = "imdb"
metric = "accuracy"

id2label = {0: "NEGATIVE", 1: "POSITIVE"}
label2id = {v: k for k, v in id2label.items()}


def log_print(message, output_capture=None):
    print(message)
    if output_capture:
        output_capture.write(message + "\n")


def run_sequence_classification_training(
    learning_rate=2e-5,
    batch_size=32,
    max_steps=5,
    output_dir="results/sequence_classification",
    output_capture=None,
    sample_size=None,
):
    log_print(f"开始序列分类训练...", output_capture)
    log_print(f"模型: {model_name}", output_capture)
    log_print(f"数据集: {dataset_name}", output_capture)
    log_print(f"学习率: {learning_rate}, 批次大小: {batch_size}, 最大步数: {max_steps}", output_capture)

    log_print(f"下载数据集 ({dataset_name})...", output_capture)
    dataset = load_dataset(dataset_name)
    
    if sample_size:
        dataset["train"] = dataset["train"].select(range(min(sample_size, len(dataset["train"]))))
        dataset["test"] = dataset["test"].select(range(min(sample_size // 5, len(dataset["test"]))))

    log_print(f"加载分词器 {model_name}...", output_capture)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=True)

    log_print(f"分词数据集...", output_capture)
    tokenized_dataset = dataset.map(tokenize_function, batched=True)

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    log_print(f"加载评估指标 ({metric})...", output_capture)
    accuracy = evaluate.load(metric)

    def compute_metrics(evaluation_preds):
        predictions, labels = evaluation_preds
        predictions = np.argmax(predictions, axis=1)
        return accuracy.compute(predictions=predictions, references=labels)

    log_print(f"实例化模型 ({model_name})...", output_capture)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2, id2label=id2label, label2id=label2id
    )

    log_print(f"创建训练参数 (权重保存在 `{output_dir}`)...", output_capture)
    training_args = TrainingArguments(
        output_dir=output_dir,
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        max_steps=max_steps,
        weight_decay=0.01,
        report_to="tensorboard",
        logging_steps=1,
    )

    log_print("创建 Trainer...", output_capture)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["test"],
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    log_print("开始训练...", output_capture)
    trainer.train()

    log_print("训练完成！", output_capture)
    log_print(f"模型已保存到: {output_dir}", output_capture)

    return trainer


def run_inference(text, model_path=None):
    tokenizer = AutoTokenizer.from_pretrained(model_path or model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path or model_name, num_labels=2, id2label=id2label, label2id=label2id
    )
    
    inputs = tokenizer(text, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
        model = model.to("cuda")
    
    model.eval()
    with torch.inference_mode():
        logits = model(**inputs).logits
    
    predicted_class = logits.argmax().item()
    return id2label[predicted_class]


if __name__ == "__main__":
    run_sequence_classification_training()
    
    text = "This was a masterpiece. Not completely faithful to the books, but enthralling from beginning to end."
    print(f"\n推理测试: {text}")
    result = run_inference(text)
    print(f"分类结果: {result}")
