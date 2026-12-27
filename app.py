"""Streamlit app. Run with: streamlit run app.py"""
import io
from pathlib import Path

import streamlit as st

from pdfqa import ModelError
from pdfqa.answer import cited_pages, load_writer, write_answer
from pdfqa.documents import DocumentError, read_pdf
from pdfqa.search import KeywordIndex, SemanticIndex, load_embedder

SAMPLE = Path(__file__).parent / "sample" / "library_handbook.pdf"
MEANING, KEYWORDS = "Meaning (Sentence Transformers + FAISS)", "Keywords (BM25)"

st.set_page_config(page_title="PDF Q&A", layout="centered")

get_embedder = st.cache_resource(show_spinner="Loading the search model")(load_embedder)
get_writer = st.cache_resource(show_spinner="Loading the answer model")(load_writer)


@st.cache_resource(show_spinner="Reading the PDF", max_entries=4)
def get_index(content, method):
    passages = read_pdf(io.BytesIO(content))
    return SemanticIndex(passages, get_embedder()) if method == MEANING else KeywordIndex(passages)


st.title("PDF Q&A")
st.write("Ask a question about a PDF and see the pages that answer it. "
         "The AI models run where this app runs, with no paid API.")

upload = st.file_uploader("Your PDF", type="pdf")
if upload is None:
    st.caption("No file yet, so you are searching a made-up library handbook.")
content = upload.getvalue() if upload else SAMPLE.read_bytes()

method = st.radio("Search by", [MEANING, KEYWORDS], horizontal=True)
written = st.checkbox("Write an answer with a local AI model", value=True)
question = st.text_input("Question", placeholder="What is the fine for an overdue book?").strip()

if question:
    try:
        index = get_index(content, method)
        results = index.search(question)
        answer = write_answer(question, results, get_writer()) if written and results else None
    except DocumentError as error:
        st.error(str(error))
        st.stop()
    except ModelError:
        st.error("The AI model could not be downloaded. Check the internet connection, "
                 "or choose Keywords and turn off the written answer.")
        st.stop()

    if not results:
        st.info("Nothing in this PDF matches that question.")
        st.stop()
    if answer:
        st.subheader("Answer")
        st.text(answer)
        pages = ", ".join(str(page) for page in cited_pages(results))
        st.caption(f"Written from the passages below (pages {pages}). Check them, because AI can make mistakes.")
    st.subheader("Matching passages")
    for score, passage in results:
        with st.container(border=True):
            st.markdown(f"**Page {passage.page}** · match score {score:.2f}")
            st.text(passage.text)
