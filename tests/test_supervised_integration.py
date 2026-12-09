from backend.text_pipeline import prepare_text

from backend.logistic_backend import predict_logistic
from backend.svm_backend import predict_svm
from backend.mlp_backend import predict_mlp


VALID_DIALECTS = {
    "EAST_MIDLANDS",
    "KENTISH",
    "NORTHERN",
    "SOUTHERN",
    "WEST_MIDLANDS",
}


def test_logistic_end_to_end(
    sample_text,
    supervised_model
):

    _, linguistic_profile = prepare_text(
        sample_text
    )

    result = predict_logistic(
        supervised_model,
        linguistic_profile
    )

    assert isinstance(result, dict)

    assert "prediction" in result
    assert "certainty" in result

    assert result["prediction"] in VALID_DIALECTS

    assert isinstance(
        result["certainty"],
        dict
    )

    assert set(result["certainty"]) == VALID_DIALECTS


def test_svm_end_to_end(
    sample_text,
    supervised_model
):

    _, linguistic_profile = prepare_text(
        sample_text
    )

    result = predict_svm(
        supervised_model,
        linguistic_profile
    )

    assert isinstance(result, dict)

    assert "prediction" in result
    assert "boundary_scores" in result

    assert result["prediction"] in VALID_DIALECTS

    assert isinstance(
        result["boundary_scores"],
        dict
    )

    assert set(
        result["boundary_scores"]
    ) == VALID_DIALECTS


def test_mlp_end_to_end(
    sample_text,
    supervised_model
):

    _, linguistic_profile = prepare_text(
        sample_text
    )

    result = predict_mlp(
        supervised_model,
        linguistic_profile
    )

    assert isinstance(result, dict)

    assert "prediction" in result
    assert "certainty" in result

    assert result["prediction"] in VALID_DIALECTS

    assert isinstance(
        result["certainty"],
        dict
    )

    assert set(
        result["certainty"]
    ) == VALID_DIALECTS

def test_all_supervised_models_process_same_profile(
    sample_text,
    supervised_model
):

    _, linguistic_profile = prepare_text(
        sample_text
    )

    logistic = predict_logistic(
        supervised_model,
        linguistic_profile
    )

    svm = predict_svm(
        supervised_model,
        linguistic_profile
    )

    mlp = predict_mlp(
        supervised_model,
        linguistic_profile
    )

    assert logistic["prediction"] in VALID_DIALECTS
    assert svm["prediction"] in VALID_DIALECTS
    assert mlp["prediction"] in VALID_DIALECTS
