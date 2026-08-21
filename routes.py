import os

from flask import Blueprint, current_app, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from classifier import classify_image, is_cat_or_dog
from utils import allowed_file

bp = Blueprint('main', __name__)


@bp.route('/', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        file = request.files.get('file')
        if file and file.filename and allowed_file(file.filename, current_app.config['ALLOWED_EXTENSIONS']):
            filename = secure_filename(file.filename)
            filepath = os.path.join(current_app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            predictions = classify_image(filepath)
            result = is_cat_or_dog(predictions)
            return render_template('result.html', filename=filename, result=result, predictions=predictions)
    return render_template('upload.html')


@bp.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(current_app.config['UPLOAD_FOLDER'], filename)
