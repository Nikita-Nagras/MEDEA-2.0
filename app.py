import os

import streamlit as st
from backend.model_loader import load_supervised_models, load_clustering_model, load_training_data, load_training_vectors
from backend.logistic_backend import predict_logistic
from backend.clustering_backend import cluster, find_nearest_profiles
from backend.svm_backend import predict_svm
from backend.mlp_backend import predict_mlp
from backend.text_pipeline import prepare_text
from backend.llm import chat_about_classification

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


def get_llm_setting(name):
    """Read LLM settings from environment variables or Streamlit secrets."""
    value = os.getenv(name)
    if value:
        return value

    try:
        return st.secrets.get(name)
    except Exception:
        # A missing local secrets file should not affect normal ML analysis.
        return None


def create_llm_context(passage, model_name, result, linguistic_profile, nearest=None):
    matched_forms = []
    for questionnaire_id, forms in linguistic_profile.matched_features.items():
        for form, count in forms.items():
            matched_forms.append({
                "questionnaire_id": str(questionnaire_id),
                "form": str(form),
                "count": int(count),
            })

    max_forms = 100
    profile_context = {
        "total_tokens": linguistic_profile.total_tokens,
        "matched_tokens": linguistic_profile.matched_tokens,
        "coverage_percent": round(linguistic_profile.coverage, 2),
        "questionnaire_items_matched": len(linguistic_profile.matched_features),
        "matched_forms": matched_forms[:max_forms],
        "matched_forms_truncated": len(matched_forms) > max_forms,
    }

    nearest_profiles = []
    if nearest is not None:
        columns = [
            column for column in ("manuscript", "filename", "county", "cluster", "similarity")
            if column in nearest.columns
        ]
        nearest_profiles = nearest[columns].to_dict(orient="records")

    if "certainty" in result:
        score_interpretation = (
            "certainty values are percentages on a 0–100 scale"
        )
    elif "boundary_scores" in result:
        score_interpretation = (
            "SVM boundary scores are raw decision scores, not probabilities"
        )
    else:
        score_interpretation = (
            "the cluster assignment and nearest-profile similarities are not dialect probabilities"
        )

    return {
        "passage": passage,
        "model": model_name,
        "result": result,
        "score_interpretation": score_interpretation,
        "linguistic_profile": profile_context,
        "nearest_profiles": nearest_profiles,
    }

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
            nearest = None

            if model == "Logistic Regression":
                result = predict_logistic(
                    supervised_model,
                    linguistic_profile
                )

            elif model == "Support Vector Machine (SVM)":
                result = predict_svm(
                    supervised_model,
                    linguistic_profile
                )

            elif model == "MLP Classifier":
                result = predict_mlp(
                    supervised_model,
                    linguistic_profile
                )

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

            st.session_state.active_analysis = {
                "passage": me_text.raw_text,
                "model": model,
                "result": result,
                "linguistic_profile": linguistic_profile,
                "nearest_profiles": nearest,
                "llm_context": create_llm_context(
                    me_text.raw_text,
                    model,
                    result,
                    linguistic_profile,
                    nearest,
                ),
            }
            # A new analysis starts a new, session-only chat context.
            st.session_state.chat_messages = []
            st.session_state.chat_error = None

        st.success("Analysis complete.")


active_analysis = st.session_state.get("active_analysis")

if active_analysis:
    if active_analysis["model"] == "Clustering/Similarity Analysis":
        display_clustering_results(
            active_analysis["result"],
            active_analysis["nearest_profiles"],
        )
    else:
        display_supervised_results(
            active_analysis["result"],
            active_analysis["linguistic_profile"],
            active_analysis["model"],
        )

    st.divider()
    st.subheader("💬 Ask about this analysis")
    st.caption(
        "The assistant receives the passage and the analysis shown above. "
        "This chat does not yet retrieve scholarly sources."
    )

    messages = st.session_state.get("chat_messages", [])
    for message in messages:
        if hasattr(st, "chat_message"):
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        elif message["role"] == "assistant":
            st.info(message["content"])
        else:
            st.write(f"**You:** {message['content']}")

    if st.session_state.get("chat_error"):
        st.error(st.session_state.chat_error)

    if hasattr(st, "chat_input") and hasattr(st, "chat_message"):
        question = st.chat_input("Ask a question about the classification")
    else:
        with st.form("classification_chat_form", clear_on_submit=True):
            question = st.text_input("Ask a question about the classification")
            submitted = st.form_submit_button("Send")
        if not submitted:
            question = None

    if question and question.strip():
        prior_messages = list(st.session_state.get("chat_messages", []))
        st.session_state.chat_messages = prior_messages + [{
            "role": "user",
            "content": question.strip(),
        }]
        st.session_state.chat_error = None

        try:
            with st.spinner("Preparing an answer..."):
                answer = chat_about_classification(
                    question=question.strip(),
                    passage=active_analysis["passage"],
                    analysis=active_analysis["llm_context"],
                    history=prior_messages,
                    api_key=get_llm_setting("OPENAI_API_KEY"),
                    model=get_llm_setting("OPENAI_MODEL"),
                )
            st.session_state.chat_messages.append({
                "role": "assistant",
                "content": answer,
            })
        except Exception as exc:
            st.session_state.chat_error = (
                f"Could not get an LLM response: {exc}"
            )

        # Render the updated transcript on the next pass without rerunning ML.
        st.rerun()
