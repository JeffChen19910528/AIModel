# Using AI to Identify Cat and Dog Photos

## Introduction
A small Flask app that classifies an uploaded photo as a cat, a dog, or
neither, using a pre-trained MobileNetV2 (ImageNet) model.

## Tools and Technologies
- **Web framework**: Flask
- **Deep learning**: TensorFlow / Keras
- **Pre-trained model**: MobileNetV2 (ImageNet weights)

## Project Structure
```
app.py         # Flask app factory + entry point
config.py      # App configuration
routes.py      # HTTP routes (upload form, result page, file serving)
classifier.py  # Model loading, preprocessing, prediction, cat/dog decision
utils.py       # Small pure helpers (e.g. allowed_file)
templates/     # Jinja2 templates
uploads/       # Uploaded images (not committed)
tests/         # pytest suite
```

Each module has a single responsibility and depends only on what it needs:
`classifier.py` imports TensorFlow lazily so the web layer, routes, and
utilities can be imported and tested without TensorFlow installed.

## Setup
```bash
pip install -r requirements.txt
```

## Run
```bash
python app.py
```
The app starts on http://127.0.0.1:5000/. The MobileNetV2 model is
downloaded and loaded into memory on the first classification request.

## Test
```bash
pip install -r requirements-dev.txt
pytest
```
The test suite mocks out the TensorFlow-dependent classification calls, so
it runs without downloading or loading the model.
