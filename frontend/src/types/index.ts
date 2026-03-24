export type TaskStatus = 'pending' | 'running' | 'completed' | 'failed';

export interface TrainingConfig {
  model_name: string;
  dataset_name: string;
  learning_rate: number;
  batch_size: number;
  max_steps: number;
}

export interface TrainingTask {
  task_id: string;
  status: TaskStatus;
  config: TrainingConfig;
  progress: number;
  logs: string;
  result: TrainingResult;
}

export interface TrainingResult {
  train_loss?: number;
  eval_accuracy?: number;
  train_runtime?: number;
  train_samples_per_second?: number;
}
