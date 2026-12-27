"""Compare keyword and semantic search on questions with known pages.

Run with: python evaluate.py            (downloads the search model once)
          python evaluate.py --keywords (no download)
"""
import argparse
from pathlib import Path

from pdfqa.documents import read_pdf
from pdfqa.search import KeywordIndex, SemanticIndex, load_embedder

SAMPLE = Path(__file__).parent / "sample" / "library_handbook.pdf"

SAME_WORDS = [
    ("How many books can I borrow?", 2),
    ("How long does a loan last?", 2),
    ("Do children pay late charges?", 3),
    ("How many people do study rooms hold?", 4),
    ("How much does color printing cost?", 5),
    ("What does a replacement card cost?", 6),
    ("When does the writing group meet?", 7),
    ("Where can meals be eaten?", 8),
]
OTHER_WORDS = [
    ("What ID do I have to show to sign up?", 1),
    ("Can I extend my checkout?", 2),
    ("What is the maximum fine for an overdue item?", 3),
    ("What happens to my reservation if I show up half an hour late?", 4),
    ("Is internet access available at no cost?", 5),
    ("What if I misplace a novel?", 6),
    ("Is there anything for toddlers at the weekend?", 7),
    ("Am I allowed to bring a coffee?", 8),
]


def first_page_correct(index, questions):
    correct = 0
    for question, page in questions:
        results = index.search(question, top=1)
        found = results[0][1].page if results else None
        correct += found == page
        if found != page:
            print(f"  missed: {question} (expected page {page}, got {found})")
    return correct


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keywords", action="store_true", help="skip the semantic model")
    args = parser.parse_args()
    passages = read_pdf(SAMPLE)
    methods = {"Keywords (BM25)": KeywordIndex(passages)}
    if not args.keywords:
        methods["Meaning (MiniLM + FAISS)"] = SemanticIndex(passages, load_embedder())
    for name, index in methods.items():
        print(name)
        same = first_page_correct(index, SAME_WORDS)
        other = first_page_correct(index, OTHER_WORDS)
        print(f"  same words as the document: {same}/{len(SAME_WORDS)}")
        print(f"  different words:            {other}/{len(OTHER_WORDS)}\n")


if __name__ == "__main__":
    main()
