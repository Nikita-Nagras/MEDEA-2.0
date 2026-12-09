import pytest

from backend.model_loader import (
    load_supervised_models,
    load_clustering_model,
    load_training_data,
    load_training_vectors,
)

@pytest.fixture(scope="session")
def supervised_model():
    return load_supervised_models()


@pytest.fixture(scope="session")
def clustering_model():
    return load_clustering_model()

@pytest.fixture(scope="session")
def training_df():
    return load_training_data()


@pytest.fixture(scope="session")
def training_vectors(clustering_model, training_df):
    return load_training_vectors(
        clustering_model["vectorizer"],
        training_df
    )

@pytest.fixture
def sample_text():
    return """
    Whan that Aprill with his shoures soote
    The droghte of March hath perced to the roote,
    And bathed every veyne in swich licóur
    Of which vertu engendred is the flour.
    """
