from flask import Blueprint, request, jsonify
from app.services.train_service import training_manager, TaskStatus

bp = Blueprint('train', __name__)


@bp.route('/', methods=['GET'])
def get_all_tasks():
    tasks = training_manager.get_all_tasks()
    result = {
        task_id: {
            "task_id": task.task_id,
            "status": task.status,
            "config": task.config,
            "progress": task.progress,
            "result": task.result
        }
        for task_id, task in tasks.items()
    }
    return jsonify(result)


@bp.route('/', methods=['POST'])
def create_training():
    config = request.json
    if not config:
        return jsonify({"error": "No configuration provided"}), 400

    task_id = training_manager.create_task(config)
    training_manager.run_training(task_id)

    return jsonify({
        "task_id": task_id,
        "status": TaskStatus.RUNNING,
        "message": "Training task started"
    }), 201


@bp.route('/<task_id>', methods=['GET'])
def get_task_status(task_id):
    task = training_manager.get_task(task_id)
    if not task:
        return jsonify({"error": "Task not found"}), 404

    return jsonify({
        "task_id": task.task_id,
        "status": task.status,
        "config": task.config,
        "progress": task.progress,
        "logs": task.logs,
        "result": task.result
    })


@bp.route('/<task_id>/logs', methods=['GET'])
def get_task_logs(task_id):
    task = training_manager.get_task(task_id)
    if not task:
        return jsonify({"error": "Task not found"}), 404

    return jsonify({
        "task_id": task_id,
        "logs": task.logs
    })
