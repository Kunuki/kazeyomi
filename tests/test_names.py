from kazeyomi.resolve import names


def test_token_key_order_independent():
    assert names.token_key("Levi Ackerman") == names.token_key("Ackerman, Levi")


def test_long_vowels():
    assert names.token_key("Satoru Gojou") == names.token_key("Gojo Satoru")


def test_native():
    assert names.normalize_native("リヴァイ・アッカーマン") == names.normalize_native("リヴァイ アッカーマン")
