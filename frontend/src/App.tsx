import { useState, useEffect, useCallback } from 'react';
import type { TrainingTask } from './types';
import { api } from './services/api';
import { TrainingForm } from './components/TrainingForm';
import { TaskList } from './components/TaskList';
import { TaskDetail } from './components/TaskDetail';
function App() {
 const [tasks, setTasks] = useState<TrainingTask[]>([]);
 const [selectedTaskId, setSelectedTaskId] = useState<string | undefined>();
 const [selectedTask, setSelectedTask] = useState<TrainingTask | null>(null);
 const [loading, setLoading] = useState(false);
 const fetchTasks = useCallback(async () => {
 try {
 const tasksData = await api.getAllTasks();
 const taskList = Object.values(tasksData);
 setTasks(taskList);
 if (selectedTaskId) {
 const task = taskList.find(t => t.task_id === selectedTaskId);
 if (task) {
 const detailedTask = await api.getTaskStatus(selectedTaskId);
 setSelectedTask(detailedTask);
 }
 }
 }
 catch (err) {
 console.error('Failed to fetch tasks:', err);
 }
 }, [selectedTaskId]);
 useEffect(() => {
 fetchTasks();
 const interval = setInterval(fetchTasks, 2000);
 return () => clearInterval(interval);
 }, [fetchTasks]);
 const handleFormSubmit = (taskId: string) => {
 setSelectedTaskId(taskId);
 };
 const handleSelectTask = async (taskId: string) => {
 setSelectedTaskId(taskId);
 setLoading(true);
 try {
 const task = await api.getTaskStatus(taskId);
 setSelectedTask(task);
 }
 catch (err) {
 console.error('Failed to fetch task details:', err);
 }
 finally {
 setLoading(false);
 }
 };
 return (<div className="min-h-screen bg-gray-100">
 <header className="bg-white shadow-sm">
 <div className="max-w-7xl mx-auto px-4 py-6">
 <h1 className="text-2xl font-bold text-gray-900">AI 模型训练平台</h1>
 <p className="text-gray-600">可视化训练测试操作界面</p>
 </div>
 </header>

 <main className="max-w-7xl mx-auto px-4 py-6">
 <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
 <div className="lg:col-span-1">
 <TrainingForm onSubmit={handleFormSubmit}/>
 </div>
 
 <div className="lg:col-span-1">
 <TaskList tasks={tasks} onSelectTask={handleSelectTask} selectedTaskId={selectedTaskId}/>
 </div>
 
 <div className="lg:col-span-1">
 {loading ? (<div className="bg-white rounded-lg shadow-md p-6 flex items-center justify-center">
 <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-blue-600"></div>
 </div>) : (<TaskDetail task={selectedTask}/>)}
 </div>
 </div>
 </main>
 </div>);
}
export default App;
