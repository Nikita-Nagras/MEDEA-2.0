def predict_mlp(model, text):
    pseudo_text = text.pseudo_text
    vectorizer = model["vectorizer"]
    supervised_models = model["models"]
    mlp_model = supervised_models["MLP"]
    label_encoder = model["mlp_encoder"]

    text_vector = vectorizer.transform(
        [pseudo_text]
    )

    prediction_numeric = mlp_model.predict(
        text_vector
    )[0]

    # Convert numeric class back to dialect label
    prediction = label_encoder.inverse_transform(
        [prediction_numeric]
    )[0]

    probabilities = mlp_model.predict_proba(
        text_vector
    )[0]

    dialects = label_encoder.classes_

    certainty = {
        dialect: round(prob * 100, 2)
        for dialect, prob in zip(
            dialects,
            probabilities
        )
    }

    return {
        "prediction": prediction,
        "certainty": certainty
    }
