from backend.metext import METext
from backend.linguistic_profile import LinguisticProfile


def prepare_text(raw_text):

    me_text = METext(raw_text)

    me_text.clean()
    me_text.tokenize()

    linguistic_profile = LinguisticProfile(
        me_text.tokens
    )

    linguistic_profile.extract_features()
    linguistic_profile.calculate_frequency_ratios()
    linguistic_profile.categorize_frequency()
    linguistic_profile.create_pseudo_text()

    return me_text, linguistic_profile
