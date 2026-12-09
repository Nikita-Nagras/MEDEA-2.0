from evaluation.evaluation import evaluate_texts


def test_evaluate_texts_end_to_end():

    texts = [
        {
            "head": "integration_test",
            "text": """
            Whan that Aprill with his shoures soote
            The droghte of March hath perced to the roote,
            And bathed every veyne in swich licóur
            Of which vertu engendred is the flour.
            """
        }
    ]

    results = evaluate_texts(texts)

    assert len(results) == 1

def test_evaluation_results_have_expected_columns():

    texts = [
        {
            "head": "integration_test",
            "text": """
            Whan that Aprill with his shoures soote
            The droghte of March hath perced to the roote,
            """
        }
    ]

    results = evaluate_texts(texts)

    expected_columns = {
        "text",
        "logistic_prediction",
        "logistic_confidence",
        "svm_prediction",
        "svm_score",
        "mlp_prediction",
        "mlp_confidence",
        "cluster",
        "cluster_description",
        "nearest_1",
        "nearest_2",
        "nearest_3",
    }

    assert expected_columns.issubset(
        results.columns
    )

def test_evaluation_predictions_are_valid():

    texts = [
        {
            "head": "integration_test",
            "text": """
            Whan that Aprill with his shoures soote
            The droghte of March hath perced to the roote,
            """
        }
    ]

    results = evaluate_texts(texts)

    valid_dialects = {
        "EAST_MIDLANDS",
        "KENTISH",
        "NORTHERN",
        "SOUTHERN",
        "WEST_MIDLANDS",
    }

    assert (
        results["logistic_prediction"]
        .isin(valid_dialects)
        .all()
    )

    assert (
        results["svm_prediction"]
        .isin(valid_dialects)
        .all()
    )

    assert (
        results["mlp_prediction"]
        .isin(valid_dialects)
        .all()
    )

def test_evaluation_processes_multiple_texts():

    texts = [
        {
            "head": "text_1",
            "text": "Whan that Aprill with his shoures soote."
        },
        {
            "head": "text_2",
            "text": "In felaweshipe and pilgrimes were they."
        },
        {
            "head": "text_3",
            "text": "The knight was of a gentil manere."
        },
    ]

    results = evaluate_texts(texts)

    assert len(results) == 3

    assert list(
        results["text"]
    ) == [
        "text_1",
        "text_2",
        "text_3",
    ]

def test_short_text_does_not_break_pipeline():

    texts = [
        {
            "head": "short_text",
            "text": "Whan that."
        }
    ]

    results = evaluate_texts(texts)

    assert len(results) == 1
