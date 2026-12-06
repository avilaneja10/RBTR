"""
This script is run only once, before any experiment.

Flow:
  read the MuSiQue dev file (every question comes with its own 20 paragraphs)
  -> put the paragraphs of all questions together and remove the duplicates, so the agent searches one collection
  -> give every paragraph an id (pid) and save them in corpus.jsonl
  -> build a BM25 index on them and save it in bm25_index/. tools/search.py loads both
  -> for every question, save its gold hops in gold.jsonl: the sub question, its answer, the pid of the paragraph
     that answers it, and which earlier hops it needs. datasets/musique.py loads this, and GoldSearch uses the hops.

Run:  PYTHONPATH=~/pylib python scripts/build_corpus.py      (bm25s is installed in ~/pylib)
Everything is saved in nextgen/data/musique.
"""
import json
import re
from collections import Counter
from pathlib import Path

import bm25s

DATA = Path("/staging/a/aaneja4/lab/nextgen/data/musique")


def main() -> None:
    questions = [json.loads(line) for line in open(DATA / "musique_ans_v1.0_dev.jsonl")]

    # 1. One collection of unique paragraphs. The same paragraph is often shared by many questions,
    #    so we use (title, text) as the key and give each unique one a pid like "p00042".
    pid_of: dict[tuple[str, str], str] = {}
    corpus = []
    for q in questions:
        for p in q["paragraphs"]:
            key = (p["title"], p["paragraph_text"])
            if key not in pid_of:
                pid_of[key] = f"p{len(pid_of):05d}"
                corpus.append({"pid": pid_of[key], "title": p["title"], "text": p["paragraph_text"]})
    with open(DATA / "corpus.jsonl", "w") as f:
        for c in corpus:
            f.write(json.dumps(c) + "\n")

    # 2. The BM25 index. We search the title and the text together, because the title is often the entity
    #    the question is about. The index keeps the paragraphs in the same order as corpus.jsonl.
    tokens = bm25s.tokenize([c["title"] + "\n" + c["text"] for c in corpus], stopwords="en", show_progress=False)
    index = bm25s.BM25()
    index.index(tokens, show_progress=False)
    index.save(str(DATA / "bm25_index"))

    # 3. The gold hops of every question.
    with open(DATA / "gold.jsonl", "w") as f:
        for q in questions:
            by_idx = {p["idx"]: p for p in q["paragraphs"]}   # paragraph_support_idx points to this idx
            hops = []
            for step in q["question_decomposition"]:
                p = by_idx[step["paragraph_support_idx"]]
                hops.append({
                    "question": step["question"],    # like "#1 >> spouse"
                    "answer": step["answer"],         # like "Miquette Giraudy"
                    "pid": pid_of[(p["title"], p["paragraph_text"])],
                    # "#1" means this hop needs the answer of hop 1. We save it as 0 based positions, like [0].
                    "needs": sorted({int(n) - 1 for n in re.findall(r"#(\d+)", step["question"])}),
                })
            f.write(json.dumps({"id": q["id"], "hop_type": q["id"].split("__")[0], "question": q["question"],
                                "answer": q["answer"], "aliases": q["answer_aliases"], "hops": hops}) + "\n")

    # A short summary, so we can check it looks right.
    print(f"{len(questions)} questions, {sum(len(q['paragraphs']) for q in questions)} paragraphs, {len(corpus)} unique")
    print("hop types:", dict(Counter(q["id"].split("__")[0] for q in questions)))


if __name__ == "__main__":
    main()
