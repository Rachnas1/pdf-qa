"""Measure search quality on real questions from SQuAD 1.1.

Each question was written by a person about one Wikipedia paragraph. Search
has to find that paragraph among all 2,067 in the file.

Run with: python benchmark.py            (downloads the search model once)
          python benchmark.py --keywords (no model)
"""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from urllib.request import urlopen

from pdfqa.documents import Passage
from pdfqa.search import HybridIndex, KeywordIndex, SemanticIndex, load_embedder

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "squad-dev-v1.1.json"
REPORT = ROOT / "results" / "benchmark.json"
# Both the version and the checksum are fixed, so every run uses the same questions.
COMMIT = "eee5fdbf62f8613a7812b03419e6b29617b74fd1"
URL = f"https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/{COMMIT}/dataset/dev-v1.1.json"
SHA256 = "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9"
DEPTH = 10


def download():
    if not DATA.exists():
        with urlopen(URL, timeout=60) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != SHA256:
            raise ValueError("The downloaded file is not the expected version.")
        DATA.parent.mkdir(exist_ok=True)
        DATA.write_bytes(content)
    return json.loads(DATA.read_text(encoding="utf-8"))


def flatten(squad):
    """Return the passages, and (question, number of its passage) pairs."""
    passages, questions = [], []
    for article in squad["data"]:
        for paragraph in article["paragraphs"]:
            number = len(passages) + 1
            passages.append(Passage(number, paragraph["context"]))
            questions += [(qa["question"].strip(), number) for qa in paragraph["qas"]]
    return passages, questions


def find_ranks(index, questions):
    """Position of the right passage for each question, or None if it is not in the top 10."""
    ranks = []
    for question, wanted in questions:
        found = [passage.page for _, passage in index.search(question, top=DEPTH)]
        ranks.append(found.index(wanted) + 1 if wanted in found else None)
    return ranks


def summarize(ranks):
    def share(k):
        return sum(r is not None and r <= k for r in ranks) / len(ranks)

    return {
        "hit@1": round(share(1), 3),
        "hit@5": round(share(5), 3),
        "mrr@10": round(sum(1 / r for r in ranks if r) / len(ranks), 3),
    }


def interval(ranks, k=5, rounds=2000, seed=0):
    """95% bootstrap interval for hit@k: how much the score moves with other questions."""
    rng = random.Random(seed)
    hits = [r is not None and r <= k for r in ranks]
    shares = sorted(sum(rng.choices(hits, k=len(hits))) / len(hits) for _ in range(rounds))
    return [round(shares[int(rounds * 0.025)], 3), round(shares[int(rounds * 0.975)], 3)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keywords", action="store_true", help="skip the semantic model")
    parser.add_argument("--questions", type=int, default=1000)
    parser.add_argument("--min-hit5", type=float, default=0, help="fail if keyword hit@5 is lower")
    args = parser.parse_args()

    passages, questions = flatten(download())
    sample = random.Random(0).sample(questions, min(args.questions, len(questions)))
    print(f"{len(sample):,} questions, {len(passages):,} passages\n")

    keywords = KeywordIndex(passages)
    methods = {"Keywords": keywords}
    if not args.keywords:
        meaning = SemanticIndex(passages, load_embedder())
        methods |= {"Meaning": meaning, "Both": HybridIndex([keywords, meaning])}

    report = {"questions": len(sample), "passages": len(passages), "methods": {}}
    for name, index in methods.items():
        start = time.perf_counter()
        ranks = find_ranks(index, sample)
        speed = (time.perf_counter() - start) / len(sample) * 1000
        scores = summarize(ranks) | {"hit@5_95%": interval(ranks), "ms_per_question": round(speed, 1)}
        report["methods"][name] = scores
        print(f"{name:<9}", "  ".join(f"{key} {value}" for key, value in scores.items()))

    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    if report["methods"]["Keywords"]["hit@5"] < args.min_hit5:
        raise SystemExit(f"Keyword hit@5 fell below {args.min_hit5}")


if __name__ == "__main__":
    main()
