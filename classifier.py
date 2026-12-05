"""MobileNetV2 (ImageNet) inference and the cat/dog decision.

TensorFlow is imported lazily so this module (and anything that depends on
`is_cat_or_dog`) can be imported and unit tested without TensorFlow installed.
"""
from labels import CAT_LABELS, DOG_LABELS


def load_predictor(top=3):
    """Load the model and return `predict(batch) -> [top predictions per row]`.

    `batch` is a float32 array of shape (n, 224, 224, 3) already scaled to
    [-1, 1]. The model is called through a compiled `tf.function` rather than
    `model.predict`, which rebuilds a data pipeline on every call.
    """
    import tensorflow as tf
    from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, decode_predictions

    model = MobileNetV2(weights='imagenet')
    forward = tf.function(
        lambda x: model(x, training=False),
        input_signature=[tf.TensorSpec([None, 224, 224, 3], tf.float32)],
    )

    def predict(batch):
        decoded = decode_predictions(forward(batch).numpy(), top=top)
        return [[(wnid, label, float(score)) for wnid, label, score in row] for row in decoded]

    return predict


def is_cat_or_dog(predictions):
    """Return 'Cat', 'Dog' or 'Neither' for the highest ranked cat/dog label."""
    for _imagenet_id, label, _score in predictions:
        if label in CAT_LABELS:
            return 'Cat'
        if label in DOG_LABELS:
            return 'Dog'
    return 'Neither'
