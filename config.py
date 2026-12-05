import os


def _env_int(name, default):
    return int(os.environ.get(name, default))


class Config:
    """Application configuration. `APP_*` environment variables override defaults."""

    BASE_DIR = os.path.abspath(os.path.dirname(__file__))
    UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

    # Server. 8000 rather than 5000, which Windows often reserves.
    HOST = os.environ.get('APP_HOST', '127.0.0.1')
    PORT = _env_int('APP_PORT', 8000)
    SERVER_THREADS = _env_int('APP_THREADS', 64)
    # Host headers we answer to (blocks DNS rebinding). Add yours when deploying.
    TRUSTED_HOSTS = os.environ.get('APP_TRUSTED_HOSTS', 'localhost,127.0.0.1').split(',')

    # Input limits.
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB
    MAX_FORM_PARTS = 10
    MAX_IMAGE_PIXELS = 50_000_000

    # Uploaded image retention.
    DISPLAY_SIZE = 800
    MAX_STORED_UPLOADS = _env_int('APP_MAX_STORED_UPLOADS', 500)
    UPLOAD_TTL_SECONDS = _env_int('APP_UPLOAD_TTL', 3600)

    # Capacity. MAX_INFLIGHT stays below SERVER_THREADS so that, when saturated,
    # spare threads can still answer 503 and serve pages.
    MAX_INFLIGHT = _env_int('APP_MAX_INFLIGHT', 48)
    DECODE_SLOTS = min(8, os.cpu_count() or 1)
    LARGE_IMAGE_PIXELS = 16_000_000
    LARGE_DECODE_SLOTS = 2
    CACHE_SIZE = 256
    INFERENCE_TIMEOUT = 30.0

    # Uploads per client IP. A rate of 0 disables limiting.
    RATE_LIMIT_PER_SECOND = _env_int('APP_RATE_LIMIT', 5)
    RATE_LIMIT_BURST = _env_int('APP_RATE_BURST', 20)
