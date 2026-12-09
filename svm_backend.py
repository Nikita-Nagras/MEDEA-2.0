import json
import os

base_path = os.path.dirname(os.path.dirname(__file__))

questionnaire_path = os.path.join(
    base_path,
    "backend",
    "questionnaire_lookup.json"
)

with open(questionnaire_path, "r", encoding="utf-8") as f:
    questionnaire_lookup = json.load(f)


def predict_svm(model, text):
    pseudo_text = text.pseudo_text
    matched_features = text.matched_features
    vectorizer = model["vectorizer"]
    supervised_models = model["models"]
    svm_model = supervised_models["SVM"]

    text_vector = vectorizer.transform(
        [pseudo_text]
    )

    prediction = svm_model.predict(
        text_vector
    )[0]

    # Raw distance from decision boundaries
    decision_scores = svm_model.decision_function(
        text_vector
    )[0]

    boundary_scores = {
        dialect: round(score, 3)
        for dialect, score in zip(
            svm_model.classes_,
            decision_scores
        )
    }

    evidence = get_svm_feature_evidence(
            svm_model,
            vectorizer,
            text_vector,
            matched_features,
            n=5
        )


    return {
        "prediction": prediction,
        "boundary_scores": boundary_scores,
        "evidence": evidence
    }

def get_svm_feature_evidence(
    svm_model,
    vectorizer,
    text_vector,
    matched_features,
    n=10
):
    feature_names = vectorizer.get_feature_names_out()

    predicted_class = svm_model.predict(text_vector)[0]
    class_index = list(svm_model.classes_).index(predicted_class)

    coefficients = svm_model.coef_[class_index]

    feature_values = text_vector.toarray()[0]

    contributions = feature_values * coefficients

    present_indices = feature_values.nonzero()[0]

    # Get unique eLALME-recognised forms
    candidate_tokens = set()

    for forms in matched_features.values():
        candidate_tokens.update(forms.keys())

    evidence = []

    for index in present_indices:

        contribution = contributions[index]

        # Only features supporting the prediction
        if contribution <= 0:
            continue

        ngram = feature_names[index]

        # Preserve char_wb word boundaries
        matching_tokens = sorted({
            token
            for token in candidate_tokens
            if ngram in f" {token} "
        })

        evidence.append({
            "ngram": ngram,
            "tfidf": round(float(feature_values[index]), 4),
            "coefficient": round(float(coefficients[index]), 4),
            "contribution": round(float(contribution), 4),
            "tokens": matching_tokens
        })

    evidence.sort(
        key=lambda item: item["contribution"],
        reverse=True
    )

    return evidence[:n]

def aggregate_questionnaire_evidence(evidence):
    aggregated = {}

    for item in evidence:
        contribution = item["contribution"]
        ngram = item["ngram"]

        for questionnaire_id, tokens in item["questionnaires"].items():

            if questionnaire_id not in aggregated:
                aggregated[questionnaire_id] = {
                    "tokens": set(),
                    "features": []
                }

            aggregated[questionnaire_id]["tokens"].update(tokens)

            aggregated[questionnaire_id]["features"].append({
                "ngram": ngram,
                "contribution": float(contribution)
            })

    # Convert sets back to lists
    for questionnaire_id, data in aggregated.items():
        data["tokens"] = sorted(data["tokens"])

    return aggregated

def add_questionnaire_descriptions(aggregated_evidence):
    for questionnaire_id, data in aggregated_evidence.items():

        json_id = f"#{questionnaire_id}"

        questionnaire = questionnaire_lookup.get(json_id)

        if questionnaire is not None:
            data["description"] = (
                questionnaire["label"]["plain"]
            )
        else:
            data["description"] = None

    return aggregated_evidence
