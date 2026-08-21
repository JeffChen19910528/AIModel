"""Image classification: loads a pre-trained MobileNetV2 model and decides
whether the top ImageNet predictions look like a cat or a dog.

TensorFlow is imported lazily so this module (and anything that depends on
`is_cat_or_dog`/`allowed_file`) can be imported and unit tested without
TensorFlow installed.
"""
import numpy as np

CAT_KEYWORDS = {
    'tabby', 'Persian_cat', 'Siamese_cat', 'Egyptian_cat', 'tiger_cat',
    'cougar', 'lynx', 'leopard', 'cheetah', 'jaguar', 'lion', 'panther',
}
DOG_KEYWORDS = {
    'Labrador_retriever', 'German_shepherd', 'golden_retriever', 'beagle',
    'bulldog', 'poodle', 'Siberian_husky', 'Chihuahua', 'boxer', 'Dachshund',
    'Pomeranian', 'Shih-Tzu', 'Cocker_spaniel', 'Border_collie', 'Great_Dane',
    'Doberman', 'Rottweiler', 'French_bulldog', 'Pug', 'Maltese_dog', 'Akita',
    'Bernese_mountain_dog', 'Corgi', 'Australian_shepherd', 'Dalmatian',
    'Schnauzer', 'Shiba_Inu', 'Saint_Bernard', 'Bichon_Frise',
}

_model = None


def get_model():
    """Lazily load and cache the MobileNetV2 model on first use."""
    global _model
    if _model is None:
        from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2
        _model = MobileNetV2(weights='imagenet')
    return _model


def load_and_preprocess_image(img_path):
    from tensorflow.keras.preprocessing import image
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    return preprocess_input(img_array)


def classify_image(img_path):
    from tensorflow.keras.applications.mobilenet_v2 import decode_predictions

    img_array = load_and_preprocess_image(img_path)
    predictions = get_model().predict(img_array)
    return decode_predictions(predictions, top=3)[0]


def is_cat_or_dog(predictions):
    for _imagenet_id, label, _score in predictions:
        if label in CAT_KEYWORDS:
            return 'Cat'
        if label in DOG_KEYWORDS:
            return 'Dog'
    return 'Neither'
