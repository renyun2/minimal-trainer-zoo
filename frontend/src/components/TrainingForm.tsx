import { useState } from 'react';
import type { TrainingConfig } from '../types';
import { api } from '../services/api';

interface TrainingFormProps {
  onSubmit: (taskId: string) => void;
}

const modelOptions = [
  { value: 'distilbert-base-uncased', label: 'DistilBERT Base Uncased' },
  { value: 'bert-base-uncased', label: 'BERT Base Uncased' },
  { value: 'roberta-base', label: 'RoBERTa Base' },
];

const datasetOptions = [
  { value: 'imdb', label: 'IMDB Movie Reviews' },
  { value: 'ag_news', label: 'AG News' },
  { value: 'emotion', label: 'Emotion Detection' },
];

export function TrainingForm({ onSubmit }: TrainingFormProps) {
  const [config, setConfig] = useState<TrainingConfig>({
    model_name: 'distilbert-base-uncased',
    dataset_name: 'imdb',
    learning_rate: 2e-5,
    batch_size: 16,
    max_steps: 10,
  });

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleChange = (field: keyof TrainingConfig, value: string | number) => {
    setConfig(prev => ({ ...prev, [field]: value }));
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError(null);

    try {
      const result = await api.createTraining(config);
      onSubmit(result.task_id);
    } catch (err) {
      setError('Failed to create training task');
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  return (<form onSubmit={handleSubmit} className="bg-white rounded-lg shadow-md p-6">
      <h2 className="text-xl font-semibold mb-4 text-gray-800">训练配置</h2>
      
      {error && (<div className="mb-4 p-3 bg-red-50 border border-red-200 rounded-md text-red-700 text-sm">
        {error}
      </div>)}

      <div className="space-y-4">
        <div>
          <label className="block text-sm font-medium text-gray-700 mb-1">模型选择</label>
          <select
            value={config.model_name}
            onChange={(e) => handleChange('model_name', e.target.value)}
            className="w-full px-3 py-2 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500"
          >
            {modelOptions.map(opt => (<option key={opt.value} value={opt.value}>{opt.label}</option>))}
          </select>
        </div>

        <div>
          <label className="block text-sm font-medium text-gray-700 mb-1">数据集</label>
          <select
            value={config.dataset_name}
            onChange={(e) => handleChange('dataset_name', e.target.value)}
            className="w-full px-3 py-2 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500"
          >
            {datasetOptions.map(opt => (<option key={opt.value} value={opt.value}>{opt.label}</option>))}
          </select>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">学习率</label>
            <input
              type="number"
              step="1e-6"
              value={config.learning_rate}
              onChange={(e) => handleChange('learning_rate', parseFloat(e.target.value))}
              className="w-full px-3 py-2 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500"
            />
          </div>

          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">批次大小</label>
            <input
              type="number"
              value={config.batch_size}
              onChange={(e) => handleChange('batch_size', parseInt(e.target.value))}
              className="w-full px-3 py-2 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500"
            />
          </div>

          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">训练步数</label>
            <input
              type="number"
              value={config.max_steps}
              onChange={(e) => handleChange('max_steps', parseInt(e.target.value))}
              className="w-full px-3 py-2 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500"
            />
          </div>
        </div>

        <button
          type="submit"
          disabled={loading}
          className="w-full py-2 px-4 bg-blue-600 text-white font-medium rounded-md hover:bg-blue-700 disabled:bg-gray-400 disabled:cursor-not-allowed transition-colors"
        >
          {loading ? '启动中...' : '开始训练'}
        </button>
      </div>
    </form>);
}

