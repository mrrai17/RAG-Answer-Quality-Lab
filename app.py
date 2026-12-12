
import streamlit as st

from src.rag_pipeline import RAGPipeline


st.set_page_config(
    page_title="RAG Answer Quality Lab",
    page_icon="🔍",
    layout="wide"
)


@st.cache_resource
def load_rag_pipeline():
    """Load the RAG pipeline and build the document index once."""

    rag = RAGPipeline()
    rag.build_index()

    return rag


st.title("🔍 RAG Answer Quality Lab")

st.write(
    "Ask questions about Artificial Intelligence, Machine Learning, "
    "Python, and related topics using your document collection."
)

st.divider()


# Load the RAG pipeline
try:
    with st.spinner("Loading documents and AI models. Please wait..."):
        rag = load_rag_pipeline()

    st.success("RAG system is ready!")

except Exception as error:
    st.error(f"Unable to initialize the RAG system: {error}")
    st.stop()


# Question input
st.subheader("Ask Your Question")

question = st.text_input(
    "Enter your question:",
    placeholder="Example: What is Machine Learning?"
)

top_k = st.slider(
    "Number of source documents to retrieve",
    min_value=1,
    max_value=5,
    value=3
)


if st.button("Generate Answer", type="primary"):

    if not question.strip():
        st.warning("Please enter a question.")

    else:
        try:
            with st.spinner("Searching documents and generating your answer..."):

                # Retrieve relevant documents
                retrieved_results = rag.retrieve(
                    question,
                    top_k=top_k
                )

                if not retrieved_results:
                    st.warning("No relevant documents were found.")

                else:
                    # Generate answer using the best retrieved context
                    best_context = retrieved_results[0]["text"]

                    answer = rag.answer_generator.generate_answer(
                        question,
                        best_context
                    )

                    # Display generated answer
                    st.subheader("Generated Answer")

                    st.write(answer)

                    st.divider()

                    # Display retrieved documents
                    st.subheader("Retrieved Source Documents")

                    for index, result in enumerate(
                        retrieved_results,
                        start=1
                    ):

                        with st.expander(
                            f"Source {index}: {result['source']}"
                        ):

                            st.write(result["text"])

                            st.caption(
                                f"Distance: {result['distance']:.4f}"
                            )

                    st.divider()

                    st.caption(
                        "Note: The answer is generated from the most "
                        "relevant retrieved document. Always verify "
                        "important information against the source."
                    )

        except Exception as error:
            st.error(f"An error occurred: {error}")


st.divider()

st.caption(
    "RAG Answer Quality Lab | Built using Python, Streamlit, "
    "FAISS, Sentence Transformers, and FLAN-T5-small"
)
