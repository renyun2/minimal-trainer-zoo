import type { TrainingTask } from '../types';

interface TaskListProps {
  tasks: TrainingTask[];
  onSelectTask: (taskId: string) => void;
  selectedTaskId?: string;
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

export function TaskList({ tasks, onSelectTask, selectedTaskId }: TaskListProps) {
  return (<div className="bg-white rounded-lg shadow-md p-6">
      <h2 className="text-xl font-semibold mb-4 text-gray-800">任务列表</h2>
      
      {tasks.length === 0 ? (<p className="text-gray-500 text-center py-8">暂无训练任务</p>) : (<div className="space-y-3 max-h-96 overflow-y-auto">
        {tasks.map(task => (<div
            key={task.task_id}
            onClick={() => onSelectTask(task.task_id)}
            className={`p-4 border rounded-lg cursor-pointer transition-all hover:shadow-md ${selectedTaskId === task.task_id ? 'border-blue-500 bg-blue-50' : 'border-gray-200 hover:border-gray-300'}`}
          >
            <div className="flex justify-between items-start mb-2">
              <div className="flex-1 min-w-0">
                <p className="font-medium text-gray-900 truncate">
                  {task.config.model_name}
                </p>
                <p className="text-sm text-gray-500">
                  {task.config.dataset_name}
                </p>
              </div>
              <span className={`px-2 py-1 text-xs font-medium rounded-full ${statusColors[task.status]}`}>
                {statusLabels[task.status]}
              </span>
            </div>
            
            {task.status === 'running' && (<div className="mt-2">
              <div className="w-full bg-gray-200 rounded-full h-2">
                <div
                  className="bg-blue-600 h-2 rounded-full transition-all"
                  style={{ width: `${task.progress}%` }}
                />
              </div>
              <p className="text-xs text-gray-500 mt-1">{task.progress}%</p>
            </div>)}
            
            {task.status === 'completed' && task.result && (<div className="mt-2 text-sm">
              <span className="text-gray-600">准确率: {task.result.eval_accuracy?.toFixed(4)}</span>
            </div>)}
          </div>))}
      </div>)}
    </div>);
}


