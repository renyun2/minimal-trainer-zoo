import axios from 'axios';
import type { TrainingConfig, TrainingTask } from '../types';

const API_BASE = '/api';

export const api = {
  async getAllTasks(): Promise<Record<string, TrainingTask>> {
    const response = await axios.get(`${API_BASE}/train/`);
    return response.data;
  },

  async createTraining(config: TrainingConfig): Promise<{ task_id: string; status: string; message: string }> {
    const response = await axios.post(`${API_BASE}/train/`, config);
    return response.data;
  },

  async getTaskStatus(taskId: string): Promise<TrainingTask> {
    const response = await axios.get(`${API_BASE}/train/${taskId}`);
    return response.data;
  },

  async getTaskLogs(taskId: string): Promise<{ task_id: string; logs: string }> {
    const response = await axios.get(`${API_BASE}/train/${taskId}/logs`);
    return response.data;
  },
};
