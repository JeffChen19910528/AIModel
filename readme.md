# Using AI to Identify Cat and Dog Photos

## Introduction
A small Flask app that classifies an uploaded photo as a cat, a dog, or
neither, using a pre-trained MobileNetV2 (ImageNet) model.

## Tools and Technologies
- **Web framework**: Flask, served by Waitress
- **Deep learning**: TensorFlow / Keras
- **Pre-trained model**: MobileNetV2 (ImageNet weights)

## Project Structure
```
app.py         # App factory (wires the components) + server entry point
config.py      # Configuration and limits
routes.py      # HTTP routes and error pages
security.py    # Rate limiting, cross-site POST blocking, security headers
service.py     # Upload pipeline: admission -> cache -> decode -> infer -> store
images.py      # Validation, decoding and re-encoding of untrusted images
inference.py   # Micro-batching inference worker
classifier.py  # Model loading and the cat/dog decision
labels.py      # ImageNet cat and dog label names
cache.py       # Thread-safe LRU cache
storage.py     # Bounded, expiring upload storage
utils.py       # Small pure helpers (e.g. allowed_file)
templates/     # Jinja2 templates
uploads/       # Uploaded images (not committed)
tests/         # pytest suite
```

## Setup
```bash
pip install -r requirements.txt
```

## Run
```bash
python app.py
```
The app starts on http://127.0.0.1:8000/. The model is loaded and warmed up
before the server accepts requests (the weights are downloaded on first run).

### Environment variables
| Variable | Default | Meaning |
|---|---|---|
| `APP_HOST` | `127.0.0.1` | Listen address |
| `APP_PORT` | `8000` | Listen port |
| `APP_TRUSTED_HOSTS` | `localhost,127.0.0.1` | Accepted `Host` headers, comma separated |
| `APP_THREADS` | `64` | Server threads |
| `APP_MAX_INFLIGHT` | `48` | Uploads processed at once; beyond this, 503 |
| `APP_RATE_LIMIT` | `5` | Uploads per second per client IP (`0` disables) |
| `APP_RATE_BURST` | `20` | Burst size for the rate limit |
| `APP_MAX_STORED_UPLOADS` | `500` | Maximum stored images |
| `APP_UPLOAD_TTL` | `3600` | Seconds before a stored image is deleted |

To serve other machines, set `APP_HOST=0.0.0.0` **and** add the host name or IP
they use to `APP_TRUSTED_HOSTS`.

## Performance design
- All inference runs on one thread that batches whatever is queued. Batches are
  padded to 2/4/8/16: with oneDNN, TensorFlow can be dramatically slower for a
  batch of exactly 1.
- The model is called through a compiled `tf.function`, not `model.predict`.
- JPEGs are decoded at reduced scale instead of full resolution.
- Identical uploads are answered from an LRU cache keyed by content hash.
- Upload cleanup is amortised O(1) per request.

## Security notes
- Uploads are decoded as JPEG/PNG only, limited to 50 megapixels, and stored
  re-encoded (no EXIF/GPS) under random names. Anyone who has an image's URL can
  view it until it expires; there are no user accounts.
- Rate limiting and caches are in memory and per process.
- Before exposing the app to the internet, put it behind a reverse proxy that
  provides TLS, connection limits and authentication. Behind a proxy, all
  clients share its IP for rate limiting unless proxy headers are configured.

## Test
```bash
pip install -r requirements-dev.txt
pytest
```
The tests inject a fake model, so TensorFlow is never loaded and no weights are
downloaded.
