import pytest

from classifier import is_cat_or_dog
from labels import CAT_LABELS, DOG_LABELS


def test_is_cat_or_dog_detects_cat():
    predictions = [('n02123045', 'tabby', 0.9), ('n02124075', 'Egyptian_cat', 0.05)]
    assert is_cat_or_dog(predictions) == 'Cat'


def test_is_cat_or_dog_detects_dog():
    predictions = [('n02088364', 'beagle', 0.8)]
    assert is_cat_or_dog(predictions) == 'Dog'


def test_is_cat_or_dog_returns_neither_when_no_match():
    predictions = [('n04285008', 'sports_car', 0.7)]
    assert is_cat_or_dog(predictions) == 'Neither'


def test_is_cat_or_dog_uses_top_match_order():
    predictions = [('n04285008', 'sports_car', 0.9), ('n02088364', 'beagle', 0.05)]
    assert is_cat_or_dog(predictions) == 'Dog'


@pytest.mark.parametrize('label, expected', [
    ('pug', 'Dog'), ('collie', 'Dog'), ('dalmatian', 'Dog'), ('toy_poodle', 'Dog'),
    ('cocker_spaniel', 'Dog'), ('tiger', 'Cat'), ('snow_leopard', 'Cat'), ('timber_wolf', 'Neither'),
])
def test_is_cat_or_dog_uses_real_imagenet_label_names(label, expected):
    assert is_cat_or_dog([('n0', label, 0.9)]) == expected


def test_label_sets_cover_all_imagenet_classes():
    assert (len(DOG_LABELS), len(CAT_LABELS)) == (118, 13)
