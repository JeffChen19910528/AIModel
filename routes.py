from flask import Blueprint, abort, current_app, render_template, request, send_from_directory

from classifier import is_cat_or_dog
from images import InvalidImage
from inference import Overloaded
from utils import allowed_file

bp = Blueprint('main', __name__)

ERROR_MESSAGES = {
    400: 'The request or image could not be processed.',
    403: 'Cross-site requests are not allowed.',
    413: 'The file is too large.',
    429: 'Too many uploads. Please wait a moment and try again.',
    500: 'Something went wrong on our side.',
    503: 'The server is busy. Please try again shortly.',
}


def _service():
    return current_app.extensions['classification']


def _error_page(status, message=None):
    headers = {'Retry-After': '1'} if status in (429, 503) else {}
    page = render_template('upload.html', error=message or ERROR_MESSAGES[status])
    return page, status, headers


@bp.route('/', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        file = request.files.get('file')
        if file and file.filename and allowed_file(file.filename, current_app.config['ALLOWED_EXTENSIONS']):
            try:
                filename, predictions = _service().classify(file.read())
            except InvalidImage as exc:
                return _error_page(400, str(exc))
            except Overloaded:
                return _error_page(503)
            return render_template('result.html', filename=filename,
                                   result=is_cat_or_dog(predictions), predictions=predictions)
    return render_template('upload.html')


@bp.route('/uploads/<filename>')
def uploaded_file(filename):
    store = _service().store
    store.evict()
    if not store.is_valid_name(filename):
        abort(404)
    response = send_from_directory(store.folder, filename, mimetype='image/jpeg')
    response.headers['Cache-Control'] = 'private, no-store'
    return response


@bp.app_errorhandler(400)
@bp.app_errorhandler(403)
@bp.app_errorhandler(413)
@bp.app_errorhandler(429)
@bp.app_errorhandler(500)
def handle_error(error):
    return _error_page(error.code)
