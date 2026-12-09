import streamlit as st
from backend.model_loader import load_supervised_models, load_clustering_model, load_training_data, load_training_vectors
from backend.logistic_backend import predict_logistic
from backend.clustering_backend import cluster, find_nearest_profiles
from backend.svm_backend import predict_svm
from backend.mlp_backend import predict_mlp
from backend.text_pipeline import prepare_text

cluster_mapping = {
    0: "Broadly Midlands (West and East)",
    1: "Southern-oriented with West Midlands influence",
    2: "Northern-oriented with West Midlands influence",
    3: "East Midlands-oriented with Southern and West Midlands influence",
    4: "Northern-oriented with East Midlands influence"
}

st.set_page_config(
    page_title="Middle English Dialect Analysis",
    page_icon="📜",
    layout="wide"
)

supervised_model = load_supervised_models()
clustering_model = load_clustering_model()
training_df = load_training_data()
training_vectors = load_training_vectors(clustering_model["vectorizer"], training_df)

def display_clustering_results(
    cluster_result,
    nearest_profiles
):
    st.divider()

    st.subheader("🔍 Similarity Analysis")

    st.write(
        "The input text has been grouped using unsupervised "
        "clustering and compared with the training profiles "
        "using character-level TF-IDF features."
    )

    # -------------------------
    # Cluster assignment
    # -------------------------

    cluster_id = cluster_result["prediction"]
    cluster_description = cluster_result["description"]

    st.subheader("Cluster Assignment")

    st.metric(
        "Cluster",
        cluster_id
    )

    st.write(
        cluster_description
    )

    # -------------------------
    # Nearest profiles
    # -------------------------

    st.subheader("Nearest Training Profiles")

    st.caption(
        "These profiles have the greatest cosine similarity "
        "to the input text. Similarity scores are not "
        "dialect probabilities."
    )

    display_df = nearest_profiles[
        ["manuscript", "county", "cluster", "similarity"]
    ].copy()

    display_df["cluster"] = display_df["cluster"].map(cluster_mapping)

    display_df.columns = [
        "Profile",
        "County",
        "Cluster",
        "Similarity"
    ]

    display_df["Similarity"] = (
        display_df["Similarity"]
        .map(lambda x: f"{x:.2f}%")
    )

    st.dataframe(
        display_df,
        hide_index=True,
        use_container_width=True
    )

def display_supervised_results(
    result,
    linguistic_profile,
    model
):

    # ==========================================
    # PREDICTION
    # ==========================================

    st.divider()

    st.subheader("Predicted Dialect")

    st.success(
        f"**{result["prediction"].replace('_', ' ')}**"
    )

    st.caption(f"Classification model: {model}")


    # ==========================================
    # MODEL CONFIDENCE
    # ==========================================

    st.subheader("Model Confidence")

    if "certainty" in result:

        certainty = result["certainty"]

        for dialect, probability in certainty.items():

            col1, col2 = st.columns([5, 1])

            with col1:
                st.write(
                    f"**{dialect.replace('_', ' ')}**"
                )

                st.progress(
                    probability / 100
                )

            with col2:
                st.write(
                    f"**{probability:.2f}%**"
                )


    elif "boundary_scores" in result:

        boundary_scores = result["boundary_scores"]

        st.caption(
            "SVM decision scores indicate the position of "
            "the input relative to each dialect decision "
            "boundary. Higher scores indicate stronger "
            "support for that class."
        )

        for dialect, score in boundary_scores.items():

            col1, col2 = st.columns([5, 1])

            with col1:
                st.write(
                    f"**{dialect.replace('_', ' ')}**"
                )

            with col2:
                st.write(
                    f"**{score:.3f}**"
                )


    # ==========================================
    # LINGUISTIC PROFILE
    # ==========================================

    st.divider()

    st.subheader("Linguistic Profile")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Tokens",
            linguistic_profile.total_tokens
        )

    with col2:
        st.metric(
            "Matched Forms",
            linguistic_profile.matched_tokens
        )

    with col3:
        st.metric(
            "Coverage",
            f"{linguistic_profile.coverage:.1f}%"
        )

    with col4:
        st.metric(
            "Questionnaire Items",
            len(linguistic_profile.matched_features)
        )


    # ==========================================
    # EVIDENCE
    # ==========================================

    if "evidence" in result:

        st.divider()

        st.subheader("Contributing Evidence")

        st.caption(
            "Character-level features with the strongest "
            "positive contributions to the predicted dialect."
        )

        evidence = result["evidence"]

        if evidence:

            for i, item in enumerate(
                evidence,
                start=1
            ):

                tokens = item.get("tokens", [])
                ngram = item.get("ngram", "")
                contribution = item.get(
                    "contribution",
                    0
                )

                token_display = ", ".join(tokens)

                with st.expander(
                    f"{i}. "
                    f"{token_display or 'Unmatched feature'} "
                    f" · +{contribution:.4f}"
                ):

                    st.write(
                        f"**Character feature:** `{ngram}`"
                    )

                    st.write(
                        f"**Contribution:** "
                        f"`{contribution:.4f}`"
                    )

                    if tokens:

                        st.write(
                            "**Observed forms:** "
                            + ", ".join(
                                f"`{token}`"
                                for token in tokens
                            )
                        )

        else:

            st.info(
                "No positive feature evidence was found "
                "for this prediction."
            )

st.title("📜 Middle English Dialect Analysis Tool")

st.write(
    """
    Upload or paste a Middle English passage below.
    """
)

text = st.text_area(
    "Middle English Text",
    height=250
)

model = st.selectbox(
    "Classification Model",
    (
        "Logistic Regression",
        "Support Vector Machine (SVM)",
        "MLP Classifier",
        "Clustering/Similarity Analysis"
    )
)

if st.button("Analyze", type="primary", use_container_width=True):

    if not text.strip():

        st.warning("Please enter some Middle English text first.")

    else:

        with st.spinner("Analysing passage..."):

            me_text, linguistic_profile = prepare_text(text)

            # ==========================================
            # SUPERVISED CLASSIFICATION
            # ==========================================

            if model == "Logistic Regression":

                result = predict_logistic(
                    supervised_model,
                    linguistic_profile
                )

                display_supervised_results(
                    result,
                    linguistic_profile,
                    model
                )

            elif model == "Support Vector Machine (SVM)":

                result = predict_svm(
                    supervised_model,
                    linguistic_profile
                )

                display_supervised_results(
                    result,
                    linguistic_profile,
                    model
                )

            elif model == "MLP Classifier":

                result = predict_mlp(
                    supervised_model,
                    linguistic_profile
                )

                display_supervised_results(
                    result,
                    linguistic_profile,
                    model
                )

            # ==========================================
            # CLUSTERING
            # ==========================================

            elif model == "Clustering/Similarity Analysis":

                result = cluster(
                    clustering_model,
                    linguistic_profile
                )

                nearest = find_nearest_profiles(
                    clustering_model,
                    training_df,
                    training_vectors,
                    linguistic_profile.pseudo_text,
                    n=5
                )

                display_clustering_results(
                    result,
                    nearest
                )

        st.success("Analysis complete.")
