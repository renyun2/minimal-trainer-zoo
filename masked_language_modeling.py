import torch
from accelerate import PartialState
from datasets import load_dataset
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

model_name = "distilroberta-base"
dataset_name = "wikitext"
dataset_config = "wikitext-2-raw-v1"


def log_print(message, output_capture=None):
    print(message)
    if output_capture:
        output_capture.write(message + "\n")


def run_masked_lm_training(
    learning_rate=2e-5,
    batch_size=8,
    epochs=2,
    output_dir="results/masked_language_modeling",
    output_capture=None,
    sample_size=500,
):
    log_print(f"开始掩码语言建模训练...", output_capture)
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
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer)

    log_print(f"实例化模型 ({model_name})...", output_capture)
    model = AutoModelForMaskedLM.from_pretrained(model_name)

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
    model = AutoModelForMaskedLM.from_pretrained(model_path or model_name)
    
    inputs = tokenizer(text, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
        model = model.to("cuda")
    
    with torch.inference_mode():
        logits = model(**inputs).logits
    
    mask_token_index = torch.where(inputs["input_ids"] == tokenizer.mask_token_id)[1]
    mask_token_logits = logits[0, mask_token_index, :]
    top_3_tokens = torch.topk(mask_token_logits, 3, dim=1).indices[0].tolist()
    
    results = []
    for token in top_3_tokens:
        results.append(text.replace(tokenizer.mask_token, tokenizer.decode([token])))
    return results


if __name__ == "__main__":
    run_masked_lm_training()
    
    text = "The Milky Way is a <mask> galaxy."
    print(f"\n推理测试: {text}")
    results = run_inference(text)
    for result in results:
        print(f"预测: {result}")
