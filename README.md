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
| Meaning (MiniLM + FAISS) | 8 of 8 | 6 of 8 |

Keyword search fails when the question uses other words, such as "fine" for "late charge". Semantic search closes part of that gap.

This is a small check on one short document, not a full benchmark.

### On real questions

`python benchmark.py` uses 1,000 questions that people wrote about Wikipedia paragraphs, from the [SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/) development set. Search has to find the right paragraph among 2,067.

| Method | Ranked first | In the top 5 | MRR@10 |
|---|---|---|---|
| Keywords (BM25) | 76.7% | 92.3% (90.6% to 93.9%) | 0.832 |
| Meaning (MiniLM + FAISS) | 63.6% | 86.4% (84.2% to 88.7%) | 0.734 |
| Both, merged by rank | 74.1% | 92.7% (91.0% to 94.3%) | 0.824 |

The ranges are 95% intervals. Keyword search beats semantic search here, the opposite of the handbook result. One likely reason is that SQuAD's writers could see the paragraph while writing, so they often reused its words. Merging both methods gives no clear gain over keywords alone.

The two rankings are merged with reciprocal rank fusion. The app does not use the merged search yet. The tests on GitHub repeat this benchmark, and fail if keyword search drops below 90% in the top 5.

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
| `evaluate.py` | Search comparison on the sample handbook |
| `benchmark.py` | Search comparison on SQuAD questions |
| `sample/` | Sample PDF and the script that makes it |

## Limitations

- Scanned PDFs need OCR first
- A small model can get answers wrong, so check the cited page
- Citations show the passages given to the model, not which sentence it used

## Credits

Models: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), both under the Apache 2.0 license.

Benchmark questions: SQuAD 1.1 by Rajpurkar, Zhang, Lopyrev and Liang, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The script downloads them, and they are not copied into this repository.
