from flask import Flask
from flask_cors import CORS


def create_app():
    app = Flask(__name__)
    CORS(app)

    from app.api import train
    app.register_blueprint(train.bp, url_prefix='/api/train')

    return app
