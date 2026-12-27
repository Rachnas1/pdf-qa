# PDF Q&A

Upload a PDF, ask a question, and get an answer with page numbers. It uses free, open-source models and needs no paid API or key.

![Search results with page numbers](docs/keyword_search.png)

*The screenshot shows keyword search on the sample handbook.*

## How it works

1. **Extract** the text from each page with pypdf
2. **Split** it into overlapping passages of 100 words
3. **Embed** each passage with Sentence Transformers (`all-MiniLM-L6-v2`)
4. **Search** for the closest passages with FAISS
5. **Answer** from those passages with a small local model (`Qwen2.5-0.5B-Instruct`)
6. **Cite** the page of every passage used

This pattern is called retrieval-augmented generation, or RAG. A keyword search (BM25, written from scratch) is included for comparison.

## Results so far

`python evaluate.py` asks 16 questions about a made-up eight-page handbook. A question counts as correct when the right page is ranked first.

| Method | Same words as the document | Different words |
|---|---|---|
| Keywords (BM25) | 8 of 8 | 3 of 8 |

Keyword search fails when the question uses other words, such as "fine" for "late charge". That is the gap semantic search is meant to close. The script measures semantic search too, and the automated tests on GitHub run it with the real model.

This is a small check on one short document, not a full benchmark.

## Run it

You need Python 3.10 or newer. The first question downloads the two models, a little over 1 GB in total.

```sh
git clone https://github.com/Rachnas1/pdf-qa.git
cd pdf-qa
pip install -r requirements.txt
streamlit run app.py
```

To run the fast tests:

```sh
pip install -r requirements-dev.txt
python -m pytest
```

Set `RUN_MODELS=1` to also test the app with the real models.

## Folders

| Path | Contents |
|---|---|
| `pdfqa/documents.py` | Reading and splitting PDFs |
| `pdfqa/search.py` | Semantic and keyword search |
| `pdfqa/answer.py` | Prompt and local answer model |
| `app.py` | Streamlit app |
| `evaluate.py` | Search comparison |
| `sample/` | Sample PDF and the script that makes it |

## Limitations

- Scanned PDFs need OCR first
- A small model can get answers wrong, so check the cited page
- Citations show the passages given to the model, not which sentence it used

## Credits

Models: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), both under the Apache 2.0 license.

Built with AI assistance from Claude.
