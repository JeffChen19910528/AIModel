from classifier import is_cat_or_dog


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
