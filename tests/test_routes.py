import io
from unittest.mock import patch

import pytest

from app import create_app
from config import Config


@pytest.fixture
def client(tmp_path):
    class TestConfig(Config):
        UPLOAD_FOLDER = str(tmp_path)
        TESTING = True

    app = create_app(TestConfig)
    return app.test_client()


def test_get_upload_page(client):
    resp = client.get('/')
    assert resp.status_code == 200
    assert b'Upload Image' in resp.data


def test_post_without_file_reshows_upload_page(client):
    resp = client.post('/', data={}, content_type='multipart/form-data')
    assert resp.status_code == 200
    assert b'Upload Image' in resp.data


def test_post_with_disallowed_extension_reshows_upload_page(client):
    data = {'file': (io.BytesIO(b'not an image'), 'cat.gif')}
    resp = client.post('/', data=data, content_type='multipart/form-data')
    assert resp.status_code == 200
    assert b'Upload Image' in resp.data


@patch('routes.is_cat_or_dog', return_value='Cat')
@patch('routes.classify_image', return_value=[('n02123045', 'tabby', 0.9)])
def test_post_with_valid_image_shows_result(mock_classify, mock_is_cat_or_dog, client):
    data = {'file': (io.BytesIO(b'fake image bytes'), 'cat.jpg')}
    resp = client.post('/', data=data, content_type='multipart/form-data')
    assert resp.status_code == 200
    assert b'Cat' in resp.data
    mock_classify.assert_called_once()
    mock_is_cat_or_dog.assert_called_once()


@patch('routes.is_cat_or_dog', return_value='Cat')
@patch('routes.classify_image', return_value=[('n02123045', 'tabby', 0.9)])
def test_uploaded_file_is_served(mock_classify, mock_is_cat_or_dog, client):
    data = {'file': (io.BytesIO(b'fake image bytes'), 'cat.jpg')}
    client.post('/', data=data, content_type='multipart/form-data')
    resp = client.get('/uploads/cat.jpg')
    assert resp.status_code == 200
