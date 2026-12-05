"""Validation and decoding of untrusted uploaded images."""
import io

import numpy as np
from PIL import Image, ImageOps

INPUT_SIZE = (224, 224)


class InvalidImage(ValueError):
    """The upload is not a JPEG/PNG image we are willing to decode."""


def process_image(data, max_pixels, display_size, decode_slot):
    """Decode uploaded bytes once; return `(model_input, jpeg_bytes)`.

    `decode_slot(pixels)` returns a context manager held while full-size pixel
    buffers exist, letting the caller bound memory by image size.

    The returned JPEG is re-encoded from pixels only, so metadata (EXIF/GPS) and
    any non-image payload in the upload are never stored or served back.
    """
    try:
        with Image.open(io.BytesIO(data), formats=('JPEG', 'PNG')) as source:
            # Dimensions come from the header: reject before allocating pixels.
            pixels = source.width * source.height
            if pixels > max_pixels:
                raise InvalidImage('image dimensions are too large')
            with decode_slot(pixels):
                # For JPEG, decode at a reduced DCT scale (up to 64x fewer pixels).
                source.draft('RGB', (display_size, display_size))
                image = source.convert('RGB')
                source.close()
                # Shrink before rotating so no second full-size copy is ever made.
                image.thumbnail((display_size, display_size))
        image = ImageOps.exif_transpose(image)
        resized = image.resize(INPUT_SIZE, Image.Resampling.BILINEAR)
        encoded = io.BytesIO()
        image.save(encoded, 'JPEG', quality=85)
    except InvalidImage:
        raise
    except Exception as exc:  # Pillow raises many types on malformed input
        raise InvalidImage('file is not a valid JPEG or PNG image') from exc

    # Same scaling as keras' mobilenet_v2.preprocess_input.
    model_input = np.asarray(resized, dtype=np.float32) / 127.5 - 1.0
    return model_input, encoded.getvalue()
