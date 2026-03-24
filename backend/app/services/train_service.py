import threading
import uuid
from typing import Dict, Any
from dataclasses import dataclass, field
from enum import Enum


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class TrainingTask:
    task_id: str
    status: TaskStatus
    config: Dict[str, Any]
    progress: float = 0.0
    logs: str = ""
    result: Dict[str, Any] = field(default_factory=dict)


class TrainingManager:
    def __init__(self):
        self.tasks: Dict[str, TrainingTask] = {}

    def create_task(self, config: Dict[str, Any]) -> str:
        task_id = str(uuid.uuid4())
        task = TrainingTask(
            task_id=task_id,
            status=TaskStatus.PENDING,
            config=config
        )
        self.tasks[task_id] = task
        return task_id

    def get_task(self, task_id: str) -> TrainingTask:
        return self.tasks.get(task_id)

    def get_all_tasks(self) -> Dict[str, TrainingTask]:
        return self.tasks

    def run_training(self, task_id: str):
        task = self.get_task(task_id)
        if not task:
            return

        task.status = TaskStatus.RUNNING

        def training_thread():
            try:
                self._run_training_logic(task)
                task.status = TaskStatus.COMPLETED
            except Exception as e:
                task.status = TaskStatus.FAILED
                task.logs += f"\nError: {str(e)}"

        thread = threading.Thread(target=training_thread)
        thread.start()

    def _run_training_logic(self, task: TrainingTask):
        config = task.config
        task.logs += "Starting training...\n"

        # Import here to avoid circular imports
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

        # Get config values
        model_name = config.get('model_name', 'distilbert-base-uncased')
        dataset_name = config.get('dataset_name', 'imdb')
        learning_rate = float(config.get('learning_rate', 2e-5))
        batch_size = int(config.get('batch_size', 16))
        max_steps = int(config.get('max_steps', 10))
        output_dir = config.get('output_dir', f'results/{task.task_id}')

        task.logs += f"Configuration:\n"
        task.logs += f"  Model: {model_name}\n"
        task.logs += f"  Dataset: {dataset_name}\n"
        task.logs += f"  Learning Rate: {learning_rate}\n"
        task.logs += f"  Batch Size: {batch_size}\n"
        task.logs += f"  Max Steps: {max_steps}\n\n"

        # Load dataset
        task.logs += f"Downloading dataset ({dataset_name})...\n"
        dataset = load_dataset(dataset_name)
        task.progress = 10

        # Tokenize the dataset
        task.logs += f"Loading tokenizer for {model_name}...\n"
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        def tokenize_function(examples):
            return tokenizer(examples["text"], truncation=True)

        task.logs += f"Tokenizing dataset...\n"
        tokenized_dataset = dataset.map(tokenize_function, batched=True)
        task.progress = 30

        data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

        # Load metric
        task.logs += f"Loading metric (accuracy)...\n"
        accuracy = evaluate.load("accuracy")
        task.progress = 40

        def compute_metrics(evaluation_preds):
            predictions, labels = evaluation_preds
            predictions = np.argmax(predictions, axis=1)
            return accuracy.compute(predictions=predictions, references=labels)

        # Load model
        task.logs += f"Instantiating model ({model_name})...\n"
        id2label = {0: "NEGATIVE", 1: "POSITIVE"}
        label2id = {v: k for k, v in id2label.items()}

        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=2, id2label=id2label, label2id=label2id
        )
        task.progress = 50

        # Training arguments
        task.logs += f"Creating training arguments...\n"
        training_args = TrainingArguments(
            output_dir=output_dir,
            learning_rate=learning_rate,
            per_device_train_batch_size=batch_size,
            max_steps=max_steps,
            weight_decay=0.01,
            report_to="none",
            logging_steps=1,
        )

        # Create trainer
        task.logs += f"Creating Trainer...\n"
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_dataset["train"],
            eval_dataset=tokenized_dataset["test"],
            data_collator=data_collator,
            compute_metrics=compute_metrics,
        )
        task.progress = 60

        # Train
        task.logs += f"Starting training...\n"
        train_result = trainer.train()
        task.progress = 90

        # Evaluate
        task.logs += f"Evaluating...\n"
        eval_result = trainer.evaluate()

        task.logs += f"\nTraining completed!\n"
        task.logs += f"Train loss: {train_result.training_loss:.4f}\n"
        task.logs += f"Eval accuracy: {eval_result['eval_accuracy']:.4f}\n"

        task.result = {
            "train_loss": float(train_result.training_loss),
            "eval_accuracy": float(eval_result['eval_accuracy']),
            "train_runtime": float(train_result.metrics.get('train_runtime', 0)),
            "train_samples_per_second": float(train_result.metrics.get('train_samples_per_second', 0)),
        }
        task.progress = 100


# Global instance
training_manager = TrainingManager()
