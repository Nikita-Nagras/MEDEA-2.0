from sklearn.metrics.pairwise import cosine_similarity

def cluster(model, text):
    pseudo_text = text.pseudo_text
    vectorizer = model["vectorizer"]
    kmeans_model = model["model"]
    cluster_mapping = model["cluster_mapping"]

    text_vector = vectorizer.transform(
        [pseudo_text]
    )

    cluster_id = kmeans_model.predict(text_vector)[0]

    return {
        "prediction": cluster_id,
        "description": cluster_mapping[cluster_id]
    }

def find_nearest_profiles(model, training_df, training_vectors, text, n=5):
    vectorizer = model["vectorizer"]

    # Transform the new text using the existing fitted vectorizer
    text_vector = vectorizer.transform([text])

    # Compare the input against every training profile
    similarities = cosine_similarity(
        text_vector,
        training_vectors
    )[0]

    # Get indices of the n highest similarities
    nearest_indices = similarities.argsort()[-n:][::-1]

    # Retrieve the corresponding profiles
    results = training_df.iloc[nearest_indices].copy()

    # Add similarity score
    results["similarity"] = (
        similarities[nearest_indices] * 100
    ).round(2)

    return results
