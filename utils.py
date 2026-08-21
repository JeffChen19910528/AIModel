def allowed_file(filename, allowed_extensions):
    """Return True if filename has one of the allowed extensions."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_extensions
