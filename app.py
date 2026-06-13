import requests
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="LLM-Powered Data Insights Assistant",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.4rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
        color: #f9fafb;
    }

    .subtitle {
        color: #9ca3af;
        font-size: 1.05rem;
        margin-bottom: 1.4rem;
    }

    .section-note {
        color: #9ca3af;
        font-size: 0.95rem;
        margin-top: -0.4rem;
        margin-bottom: 1rem;
    }

    div[data-testid="stMetric"] {
        background: #111827;
        border: 1px solid #374151;
        border-radius: 8px;
        padding: 14px;
    }

    div[data-testid="stMetric"] * {
        color: #f9fafb !important;
    }

    .stButton > button {
        width: 100%;
        border-radius: 8px;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="main-title">LLM-Powered Data Insights Assistant</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">Upload a CSV dataset, explore it visually, and use a local Ollama LLM to generate summaries, insights, recommendations, and answers.</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Setup")

    model_name = st.selectbox(
        "Ollama Model",
        ["tinyllama:latest", "phi3:latest", "llama3.2:latest"],
    )

    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
    st.caption("This app uses Ollama locally. No API key is required.")


def create_data_context(df):
    sample_df = df.head(3).astype(str)

    return f"""
Columns:
{list(df.columns)}

Rows: {df.shape[0]}
Columns count: {df.shape[1]}

Data types:
{df.dtypes.to_string()}

Missing values:
{df.isnull().sum().to_string()}

Summary:
{df.describe(include="all").to_string()}

Sample rows:
{sample_df.to_string()}
"""


def ask_llm(df, user_task, model_name):
    prompt = f"""
You are a data analyst.

Use only the dataset context below.
Answer shortly and clearly.

Dataset context:
{create_data_context(df)}

Question:
{user_task}

Answer in 5 to 8 lines:
"""

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": model_name,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "num_predict": 120,
                    "num_ctx": 1024,
                },
            },
            timeout=120,
        )

        response.raise_for_status()
        return response.json()["response"]

    except requests.exceptions.ConnectionError:
        return "Ollama is not running. Open PowerShell and run: ollama serve"

    except requests.exceptions.ReadTimeout:
        return "The local LLM took too long. Use tinyllama:latest, ask a shorter question, or try again."

    except requests.exceptions.HTTPError as error:
        if error.response.status_code == 404:
            return (
                f"Model '{model_name}' was not found in Ollama. "
                f"Run this in PowerShell: ollama pull {model_name}"
            )
        return f"HTTP error from Ollama: {error}"

    except Exception as error:
        return f"Error while calling local Ollama LLM: {error}"


if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    metric_1, metric_2, metric_3, metric_4 = st.columns(4)

    with metric_1:
        st.metric("Rows", df.shape[0])

    with metric_2:
        st.metric("Columns", df.shape[1])

    with metric_3:
        st.metric("Missing Values", int(df.isnull().sum().sum()))

    with metric_4:
        numeric_count = len(df.select_dtypes(include=["int64", "float64"]).columns)
        st.metric("Numeric Columns", numeric_count)

    tab_overview, tab_visuals, tab_llm = st.tabs(
        ["Dataset Overview", "Visual Analysis", "LLM Assistant"]
    )

    with tab_overview:
        st.subheader("Dataset Preview")
        st.markdown(
            '<div class="section-note">First rows from the uploaded CSV.</div>',
            unsafe_allow_html=True,
        )
        st.dataframe(df.head(10), use_container_width=True)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Column Names")
            st.write(list(df.columns))

        with col2:
            st.subheader("Missing Values")
            st.write(df.isnull().sum())

        st.subheader("Summary Statistics")
        st.dataframe(df.describe(include="all"), use_container_width=True)

    with tab_visuals:
        st.subheader("Chart Builder")
        st.markdown(
            '<div class="section-note">Select a numeric column to view its distribution.</div>',
            unsafe_allow_html=True,
        )

        numeric_columns = df.select_dtypes(include=["int64", "float64"]).columns

        if len(numeric_columns) > 0:
            selected_column = st.selectbox("Numeric column", numeric_columns)

            fig, ax = plt.subplots(figsize=(8, 4))
            ax.hist(
                df[selected_column].dropna(),
                bins=20,
                color="#2563eb",
                edgecolor="white",
            )
            ax.set_xlabel(selected_column)
            ax.set_ylabel("Frequency")
            ax.set_title(f"Distribution of {selected_column}")

            st.pyplot(fig, use_container_width=True)
        else:
            st.warning("No numeric columns found for chart.")

    with tab_llm:
        st.subheader("LLM Features")
        st.markdown(
            '<div class="section-note">Use a local Ollama LLM to summarize the dataset, find insights, generate recommendations, or answer your own question.</div>',
            unsafe_allow_html=True,
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            if st.button("Generate Summary"):
                with st.spinner("Generating summary..."):
                    answer = ask_llm(df, "Summarize this dataset.", model_name)
                    st.success(answer)

        with col2:
            if st.button("Generate Key Insights"):
                with st.spinner("Finding insights..."):
                    answer = ask_llm(df, "Give key insights from this dataset.", model_name)
                    st.success(answer)

        with col3:
            if st.button("Generate Recommendations"):
                with st.spinner("Generating recommendations..."):
                    answer = ask_llm(df, "Give recommendations based on this dataset.", model_name)
                    st.success(answer)

        st.divider()

        st.subheader("Ask a Question About the Data")
        question = st.text_input(
            "Ask anything about the uploaded dataset",
            placeholder="Example: Which product is most popular?",
        )

        if question:
            with st.spinner("Thinking..."):
                answer = ask_llm(df, question, model_name)
                st.success(answer)

else:
    st.info("Upload a CSV file from the sidebar to start.")