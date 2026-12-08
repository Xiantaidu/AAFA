from aafa.real_pair_validation import _format_mae


def test_pair_validation_formats_missing_mae_as_na():
    assert _format_mae(None) == "n/a"
    assert _format_mae(12.345) == "12.3"
