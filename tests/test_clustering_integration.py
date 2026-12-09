from backend.text_pipeline import prepare_text
import numpy as np
from backend.clustering_backend import (
    cluster,
    find_nearest_profiles
)


def test_clustering_end_to_end(
    sample_text,
    clustering_model
):

    _, linguistic_profile = prepare_text(
        sample_text
    )

    result = cluster(
        clustering_model,
        linguistic_profile
    )

    assert isinstance(result, dict)

    assert "prediction" in result
    assert "description" in result

    assert isinstance(
        result["prediction"],
        (int, np.integer)
    )

    assert isinstance(
        result["description"],
        str
    )

    assert result["description"] != ""

def test_nearest_profiles_end_to_end(
    sample_text,
    clustering_model,
    training_df,
    training_vectors
):

    _, linguistic_profile = prepare_text(
        sample_text
    )

    nearest = find_nearest_profiles(
        clustering_model,
        training_df,
        training_vectors,
        linguistic_profile.pseudo_text,
        n=3
    )

    assert len(nearest) == 3

    assert "filename" in nearest.columns
    assert "county" in nearest.columns
    assert "cluster" in nearest.columns
    assert "similarity" in nearest.columns

def test_nearest_profile_similarity_is_valid(
    sample_text,
    clustering_model,
    training_df,
    training_vectors
):

    _, linguistic_profile = prepare_text(
        sample_text
    )

    nearest = find_nearest_profiles(
        clustering_model,
        training_df,
        training_vectors,
        linguistic_profile.pseudo_text,
        n=3
    )

    assert nearest["similarity"].between(
        0,
        100
    ).all()
