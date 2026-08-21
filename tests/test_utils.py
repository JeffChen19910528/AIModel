from utils import allowed_file

EXTS = {'png', 'jpg', 'jpeg'}


def test_allowed_file_accepts_known_extension():
    assert allowed_file('cat.jpg', EXTS)


def test_allowed_file_is_case_insensitive():
    assert allowed_file('cat.JPG', EXTS)


def test_allowed_file_rejects_unknown_extension():
    assert not allowed_file('cat.gif', EXTS)


def test_allowed_file_rejects_missing_extension():
    assert not allowed_file('cat', EXTS)
