import type { TrainingTask } from '../types';

interface TaskDetailProps {
  task: TrainingTask | null;
}

const statusColors: Record<string, string> = {
  pending: 'bg-yellow-100 text-yellow-800',
  running: 'bg-blue-100 text-blue-800',
  completed: 'bg-green-100 text-green-800',
  failed: 'bg-red-100 text-red-800',
};

const statusLabels: Record<string, string> = {
  pending: '等待中',
  running: '训练中',
  completed: '已完成',
  failed: '失败',
};

export function TaskDetail({ task }: TaskDetailProps) {
  if (!task) {
    return (<div className="bg-white rounded-lg shadow-md p-6">
      <h2 className="text-xl font-semibold mb-4 text-gray-800">任务详情</h2>
      <p className="text-gray-500 text-center py-8">请选择一个任务查看详情</p>
    </div>);
  }

  return (<div className="bg-white rounded-lg shadow-md p-6">
      <h2 className="text-xl font-semibold mb-4 text-gray-800">任务详情</h2>
      
      <div className="space-y-4">
        <div>
          <label className="block text-sm font-medium text-gray-700 mb-1">任务ID</label>
          <p className="text-gray-900 font-mono text-sm">{task.task_id}</p>
        </div>

        <div>
          <label className="block text-sm font-medium text-gray-700 mb-1">状态</label>
          <span className={`px-3 py-1 text-sm font-medium rounded-full ${statusColors[task.status]}`}>
            {statusLabels[task.status]}
          </span>
        </div>

        {task.status === 'running' && (<div>
          <label className="block text-sm font-medium text-gray-700 mb-1">训练进度</label>
          <div className="w-full bg-gray-200 rounded-full h-3">
            <div
              className="bg-blue-600 h-3 rounded-full transition-all"
              style={{ width: `${task.progress}%` }}
            />
          </div>
          <p className="text-sm text-gray-600 mt-1">{task.progress}%</p>
        </div>)}

        <div className="grid grid-cols-2 gap-4">
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">模型</label>
            <p className="text-gray-900">{task.config.model_name}</p>
          </div>
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">数据集</label>
            <p className="text-gray-900">{task.config.dataset_name}</p>
          </div>
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">学习率</label>
            <p className="text-gray-900">{task.config.learning_rate}</p>
          </div>
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-1">批次大小</label>
            <p className="text-gray-900">{task.config.batch_size}</p>
          </div>
        </div>

        {task.status === 'completed' && task.result && (<div className="border-t pt-4">
          <h3 className="font-medium text-gray-800 mb-3">训练结果</h3>
          <div className="grid grid-cols-2 gap-4">
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">训练损失</label>
              <p className="text-gray-900 font-medium">{task.result.train_loss?.toFixed(4)}</p>
            </div>
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">准确率</label>
              <p className="text-gray-900 font-medium">{task.result.eval_accuracy?.toFixed(4)}</p>
            </div>
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">训练时间(s)</label>
              <p className="text-gray-900 font-medium">{task.result.train_runtime?.toFixed(2)}</p>
            </div>
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">每秒样本数</label>
              <p className="text-gray-900 font-medium">{task.result.train_samples_per_second?.toFixed(2)}</p>
            </div>
          </div>
        </div>)}

        {task.logs && (<div className="border-t pt-4">
          <h3 className="font-medium text-gray-800 mb-2">训练日志</h3>
          <div className="bg-gray-900 rounded-lg p-4 max-h-64 overflow-y-auto">
            <pre className="text-green-400 text-sm font-mono whitespace-pre-wrap">{task.logs}</pre>
          </div>
        </div>)}
      </div>
    </div>);
}

