from backend.text_pipeline import prepare_text


def test_prepare_text_returns_linguistic_profile(sample_text):

    me_text, linguistic_profile = prepare_text(sample_text)

    assert me_text is not None
    assert linguistic_profile is not None


def test_prepare_text_creates_pseudo_text(sample_text):

    me_text, linguistic_profile = prepare_text(sample_text)

    assert hasattr(
        linguistic_profile,
        "pseudo_text"
    )

    assert isinstance(
        linguistic_profile.pseudo_text,
        str
    )


def test_prepare_text_creates_profile_statistics(sample_text):

    me_text, linguistic_profile = prepare_text(sample_text)

    assert linguistic_profile.total_tokens >= 0
    assert linguistic_profile.matched_tokens >= 0

    assert 0 <= linguistic_profile.coverage <= 100


def test_prepare_text_creates_matched_features(sample_text):

    me_text, linguistic_profile = prepare_text(sample_text)

    assert hasattr(
        linguistic_profile,
        "matched_features"
    )

    assert isinstance(
        linguistic_profile.matched_features,
        (list, dict)
    )
