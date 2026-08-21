import os

from flask import Flask

from config import Config
from routes import bp


def create_app(config_class=Config):
    app = Flask(__name__)
    app.config.from_object(config_class)
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    app.register_blueprint(bp)
    return app


if __name__ == '__main__':
    create_app().run(debug=True)
