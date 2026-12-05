import io
import re

import pytest
from PIL import Image

from app import create_app
from config import Config

PREDICTIONS = [('n02123045', 'tabby', 0.9)]


def fake_loader():
    return lambda batch: [PREDICTIONS for _ in batch]


def image_bytes(fmt='JPEG', size=(64, 48), color=(200, 10, 10), **save_args):
    buffer = io.BytesIO()
    Image.new('RGB', size, color).save(buffer, fmt, **save_args)
    return buffer.getvalue()


def make_client(tmp_path, loader=fake_loader, **overrides):
    settings = {'UPLOAD_FOLDER': str(tmp_path), 'TESTING': True, 'RATE_LIMIT_PER_SECOND': 0, **overrides}
    return create_app(type('TestConfig', (Config,), settings), predictor_loader=loader).test_client()


@pytest.fixture
def client(tmp_path):
    return make_client(tmp_path)


def upload(client, data, name='cat.jpg', **kwargs):
    return client.post('/', data={'file': (io.BytesIO(data), name)},
                       content_type='multipart/form-data', **kwargs)


def image_url(response):
    return re.search(r'<img src="([^"]+)"', response.get_data(as_text=True)).group(1)


def test_get_upload_page(client):
    resp = client.get('/')
    assert resp.status_code == 200
    assert b'Upload Image' in resp.data


def test_post_without_file_reshows_upload_page(client):
    resp = client.post('/', data={}, content_type='multipart/form-data')
    assert resp.status_code == 200
    assert b'Upload Image' in resp.data


def test_post_with_disallowed_extension_reshows_upload_page(client):
    resp = upload(client, b'not an image', 'cat.gif')
    assert resp.status_code == 200
    assert b'Upload Image' in resp.data


@pytest.mark.parametrize('name', ['cat.jpg', 'cat.PNG', '貓.jpg', '.jpg', '../../app.jpg', 'a' * 300 + '.jpg', 'CON.jpg'])
def test_valid_image_is_classified_whatever_its_name(client, name):
    resp = upload(client, image_bytes(), name)
    assert resp.status_code == 200
    assert b'classified as: Cat' in resp.data
    assert re.fullmatch(r'/uploads/[0-9a-f]{32}\.jpg', image_url(resp))


@pytest.mark.parametrize('data', [b'<script>alert(1)</script>', b'', image_bytes()[:40], image_bytes('GIF')])
def test_invalid_content_is_rejected_and_not_stored(client, tmp_path, data):
    resp = upload(client, data)
    assert resp.status_code == 400
    assert list(tmp_path.iterdir()) == []


def test_oversized_dimensions_are_rejected(tmp_path):
    client = make_client(tmp_path, MAX_IMAGE_PIXELS=1000)
    assert upload(client, image_bytes('PNG', (100, 100)), 'a.png').status_code == 400


def test_same_filename_never_overwrites(client):
    first = upload(client, image_bytes(color=(255, 0, 0)))
    second = upload(client, image_bytes(color=(0, 0, 255)))
    assert image_url(first) != image_url(second)
    assert client.get(image_url(first)).data != client.get(image_url(second)).data


def test_stored_image_drops_metadata_and_trailing_payload(client):
    exif = Image.Exif()
    exif[0x010F] = 'SECRET-CAMERA'
    resp = upload(client, image_bytes(exif=exif) + b'<?php evil ?>')
    served = client.get(image_url(resp))
    assert served.status_code == 200
    assert served.mimetype == 'image/jpeg'
    assert b'SECRET-CAMERA' not in served.data and b'evil' not in served.data


def test_exif_orientation_is_applied(client):
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees
    resp = upload(client, image_bytes(size=(64, 48), exif=exif))
    served = Image.open(io.BytesIO(client.get(image_url(resp)).data))
    assert served.size == (48, 64)


@pytest.mark.parametrize('path', ['/uploads/cat.jpg', '/uploads/.gitkeep', '/uploads/..%2fapp.py'])
def test_only_generated_names_are_served(client, tmp_path, path):
    (tmp_path / 'cat.jpg').write_bytes(b'x')
    (tmp_path / '.gitkeep').write_bytes(b'')
    assert client.get(path).status_code == 404


@pytest.mark.parametrize('headers, status', [
    ({'Sec-Fetch-Site': 'cross-site'}, 403),
    ({'Origin': 'http://evil.example'}, 403),
    ({'Origin': 'null'}, 403),
    ({'Sec-Fetch-Site': 'same-origin'}, 200),
    ({'Origin': 'http://localhost'}, 200),
])
def test_cross_site_posts_are_blocked(client, headers, status):
    assert upload(client, image_bytes(), headers=headers).status_code == status


def test_security_headers(client):
    headers = client.get('/').headers
    assert headers['X-Content-Type-Options'] == 'nosniff'
    assert headers['X-Frame-Options'] == 'DENY'
    assert "default-src 'none'" in headers['Content-Security-Policy']


def test_untrusted_host_is_rejected(client):
    assert client.get('/', headers={'Host': 'attacker.example'}).status_code == 400


def test_untrusted_host_cross_site_post_does_not_crash(client):
    resp = upload(client, image_bytes(), headers={'Host': 'attacker.example', 'Origin': 'http://x'})
    assert resp.status_code in (400, 403)


def test_rate_limit(tmp_path):
    client = make_client(tmp_path, RATE_LIMIT_PER_SECOND=1, RATE_LIMIT_BURST=2)
    codes = [upload(client, image_bytes()).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_oversized_body_is_rejected(tmp_path):
    client = make_client(tmp_path, MAX_CONTENT_LENGTH=1024)
    assert upload(client, b'x' * 4096).status_code == 413


def test_overload_returns_503(tmp_path):
    client = make_client(tmp_path, MAX_INFLIGHT=1)
    client.application.extensions['classification']._inflight.acquire()
    resp = upload(client, image_bytes())
    assert resp.status_code == 503
    assert resp.headers['Retry-After'] == '1'


def test_model_failure_returns_generic_500(tmp_path):
    def broken_loader():
        raise RuntimeError('secret internal detail')

    client = make_client(tmp_path, loader=broken_loader, TESTING=False)
    resp = upload(client, image_bytes())
    assert resp.status_code == 500
    assert b'secret internal detail' not in resp.data
