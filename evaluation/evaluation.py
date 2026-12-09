import pandas as pd

from backend.text_pipeline import prepare_text
from backend.model_loader import (
    load_supervised_models,
    load_clustering_model,
    load_training_data,
    load_training_vectors
)
from backend.logistic_backend import predict_logistic
from backend.svm_backend import predict_svm
from backend.mlp_backend import predict_mlp
from backend.clustering_backend import (
    cluster,
    find_nearest_profiles
)


def evaluate_texts(texts):

    supervised_model = load_supervised_models()
    clustering_model = load_clustering_model()
    training_df = load_training_data()

    training_vectors = load_training_vectors(
        clustering_model["vectorizer"],
        training_df
    )

    results = []

    for item in texts:

        head = item["head"]
        text = item["text"]

        me_text, linguistic_profile = prepare_text(text)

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

        cluster_result = cluster(
            clustering_model,
            linguistic_profile
        )

        nearest = find_nearest_profiles(
            clustering_model,
            training_df,
            training_vectors,
            linguistic_profile.pseudo_text,
            n=3
        )

        results.append({
            "text": head,

            "logistic_prediction":
                logistic["prediction"],

            "logistic_confidence":
                max(logistic["certainty"].values()),

            "svm_prediction":
                svm["prediction"],

            "svm_score":
                max(svm["boundary_scores"].values()),

            "mlp_prediction":
                mlp["prediction"],

            "mlp_confidence":
                max(mlp["certainty"].values()),

            "cluster":
                cluster_result["prediction"],

            "cluster_description":
                cluster_result["description"],

            "nearest_1":
                nearest.iloc[0]["county"],

            "nearest_2":
                nearest.iloc[1]["county"],

            "nearest_3":
                nearest.iloc[2]["county"],
        })

    return pd.DataFrame(results)
