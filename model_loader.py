import joblib
import os
import pandas as pd

def load_training_data():
    base_path = os.path.dirname(os.path.abspath(__file__))

    training_df = pd.read_csv(
        os.path.join(base_path, "eLALME_training_data.csv")
    )

    return training_df

def load_training_vectors(vectorizer, training_df):
    training_vectors = vectorizer.transform(
    training_df["text"]
)
    return training_vectors

def load_clustering_model():
    base_path = os.path.dirname(os.path.dirname(__file__))

    clustering_vectorizer = joblib.load(
        os.path.join(base_path, "models", "clustering_vectorizer.joblib")
    )

    kmeans_model = joblib.load(
        os.path.join(base_path, "models", "kmeans_model.joblib")
    )

    cluster_mapping = joblib.load(
        os.path.join(base_path, "models", "cluster_mapping.joblib")
    )


    return {
        "vectorizer": clustering_vectorizer,
        "model": kmeans_model,
        "cluster_mapping": cluster_mapping
    }

def load_supervised_models():

    base_path = os.path.dirname(os.path.dirname(__file__))
    models_path = os.path.join(base_path, "models")

    vectorizer = joblib.load(
        os.path.join(models_path, "supervised_vectorizer.joblib")
    )

    logistic_model = joblib.load(
        os.path.join(models_path, "logistic_regression.joblib")
    )

    svm_model = joblib.load(
        os.path.join(models_path, "svm_linear.joblib")
    )

    mlp_model = joblib.load(
        os.path.join(models_path, "mlp_classifier.joblib")
    )

    mlp_encoder = joblib.load(
        os.path.join(models_path, "mlp_label_encoder.joblib")
    )

    return {
        "vectorizer": vectorizer,
        "models": {
            "Logistic Regression": logistic_model,
            "SVM": svm_model,
            "MLP": mlp_model
        },
        "mlp_encoder": mlp_encoder
    }
