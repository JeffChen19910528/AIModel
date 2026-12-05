from flask import Flask

from classifier import load_predictor
from config import Config
from inference import MicroBatcher
from routes import bp
from security import init_security
from service import ClassificationService
from storage import UploadStore


def create_app(config_class=Config, predictor_loader=load_predictor):
    app = Flask(__name__)
    app.config.from_object(config_class)
    batcher = MicroBatcher(predictor_loader,
                           max_queue=app.config['MAX_INFLIGHT'],
                           timeout=app.config['INFERENCE_TIMEOUT'])
    store = UploadStore(app.config['UPLOAD_FOLDER'],
                        max_files=app.config['MAX_STORED_UPLOADS'],
                        ttl_seconds=app.config['UPLOAD_TTL_SECONDS'])
    app.extensions['batcher'] = batcher
    app.extensions['classification'] = ClassificationService(
        batcher, store,
        max_pixels=app.config['MAX_IMAGE_PIXELS'],
        display_size=app.config['DISPLAY_SIZE'],
        max_inflight=app.config['MAX_INFLIGHT'],
        decode_slots=app.config['DECODE_SLOTS'],
        large_pixels=app.config['LARGE_IMAGE_PIXELS'],
        large_decode_slots=app.config['LARGE_DECODE_SLOTS'],
        cache_size=app.config['CACHE_SIZE'],
    )
    init_security(app)
    app.register_blueprint(bp)
    return app


def main():
    from waitress import serve

    app = create_app()
    print('Loading model...', flush=True)
    app.extensions['batcher'].warm_up()
    host, port = app.config['HOST'], app.config['PORT']
    print(f'Serving on http://{host}:{port}/', flush=True)
    serve(app, host=host, port=port,
          threads=app.config['SERVER_THREADS'],
          connection_limit=200,
          channel_timeout=60,
          max_request_body_size=app.config['MAX_CONTENT_LENGTH'] + 64 * 1024,
          ident=None)


if __name__ == '__main__':
    main()
