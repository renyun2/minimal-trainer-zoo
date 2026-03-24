from accelerate import PartialState
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)
import sys

model_name = "distilgpt2"
dataset_name = "wikitext"
dataset_config = "wikitext-2-raw-v1"


def log_print(message, output_capture=None):
    print(message)
    if output_capture:
        output_capture.write(message + "\n")


def run_causal_lm_training(
    learning_rate=2e-5,
    batch_size=8,
    epochs=2,
    output_dir="results/causal_language_modeling",
    output_capture=None,
    sample_size=500,
):
    log_print(f"开始因果语言建模训练...", output_capture)
    log_print(f"模型: {model_name}", output_capture)
    log_print(f"数据集: {dataset_name}/{dataset_config}", output_capture)
    log_print(f"学习率: {learning_rate}, 批次大小: {batch_size}, 轮数: {epochs}", output_capture)

    log_print(f"下载数据集 ({dataset_name})...", output_capture)
    dataset = load_dataset(dataset_name, dataset_config, split=f"train[:{sample_size}]")
    dataset = dataset.train_test_split(test_size=0.2)

    log_print(f"加载分词器 {model_name}...", output_capture)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize_function(examples):
        return tokenizer(examples["text"])

    log_print(f"分词数据集...", output_capture)
    tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=dataset["train"].column_names)

    block_size = 128

    def group_texts(examples):
        concatenated_examples = {k: sum(examples[k], []) for k in examples.keys()}
        total_length = len(concatenated_examples[list(examples.keys())[0]])
        if total_length >= block_size:
            total_length = (total_length // block_size) * block_size
        result = {
            k: [t[i : i + block_size] for i in range(0, total_length, block_size)]
            for k, t in concatenated_examples.items()
        }
        result["labels"] = result["input_ids"].copy()
        return result

    tokenized_dataset = tokenized_dataset.map(group_texts, batched=True)

    tokenizer.pad_token = tokenizer.eos_token
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    log_print(f"实例化模型 ({model_name})...", output_capture)
    model = AutoModelForCausalLM.from_pretrained(model_name)

    log_print(f"创建训练参数 (权重保存在 `{output_dir}`)...", output_capture)
    training_args = TrainingArguments(
        output_dir=output_dir,
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        weight_decay=0.01,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_steps=10,
    )

    log_print("创建 Trainer...", output_capture)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["test"],
        data_collator=data_collator,
    )

    log_print("开始训练...", output_capture)
    trainer.train()

    log_print("训练完成！", output_capture)
    log_print(f"模型已保存到: {output_dir}", output_capture)

    return trainer


def run_inference(text, model_path=None):
    tokenizer = AutoTokenizer.from_pretrained(model_path or model_name)
    model = AutoModelForCausalLM.from_pretrained(model_path or model_name)
    
    inputs = tokenizer(text, return_tensors="pt")
    if PartialState().device.type != "cpu":
        inputs = {k: v.to(PartialState().device) for k, v in inputs.items()}
        model = model.to(PartialState().device)
    
    outputs = model.generate(**inputs, max_new_tokens=100, do_sample=True, top_k=50, top_p=0.95)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


if __name__ == "__main__":
    run_causal_lm_training()
    
    text = "Somatic hypermutation allows the immune system to"
    print(f"\n推理测试: {text}")
    result = run_inference(text)
    print(f"生成结果: {result}")
