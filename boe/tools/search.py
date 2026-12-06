from boe.tools.base import Tool

import json
import threading
from pathlib import Path

import bm25s
import numpy as np

class BM25Search(Tool):
    name = "search"
    description = "Search a collection of Wikipedia paragraphs. Returns the best matching paragraphs with their title."
    parameters = {"type": "object",
                  "properties": {"query": {"type": "string", "description": "What to search for."},
                                 "k": {"type": "integer", "description": "How many paragraphs to return (default 5, at most 20)."}},
                  "required": ["query"]}


    def __init__(self, data_dir:Path, tokenizer) -> None:
        """ Read the json file corresponding the wiki database """
        super().__init__(tokenizer)
        self.data_dir = Path(data_dir)
        self.corpus = [json.loads(line) for line in open(self.data_dir / "corpus.jsonl")]
        # corpus[i] represents {"pid", "title", "text"}
        self.index = bm25s.BM25.load(str(self.data_dir / "bm25_index"))

    def scores(self, query : str) -> np.ndarray:
        """ Returns score for every document and return in an array. Later one can select topk """
        words = bm25s.tokenize([query], stopwords="en", return_ids=False, show_progress=False)[0]
        return self.index.get_scores(words) if words else np.zeros(len(self.corpus))

    def _execute(self, args: dict) -> tuple[str, list[str], dict]:
        """ we need to return (output, content_keys, details). """
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("search needs a 'query' text")

        k = max(1, min(20, int(args.get("k", 5)))) # If not given use 5 as default and max is 20 and min is 1
        scores = self.scores(query)
        if scores.max() == 0: # Only stopwords
            return "No paragraph matches this query.", [], {"k": k, "pids": []}
        hits = [int(i) for i in np.argsort(-scores)[:k]]        
        pids = [self.corpus[i]["pid"] for i in hits] # Get the pids of the documents fetched
        # Output that will be given to the LLM
        output = "\n\n".join(f"[{self.corpus[i]['pid']}] {self.corpus[i]['title']}\n{self.corpus[i]['text']}" for i in hits)

        return output, pids, {"k": k, "pids": pids}

class DenseSearch(Tool):
    name = "search"
    description = "Search a collection of Wikipedia paragraphs. Returns the best matching paragraphs with their title."
    parameters = {"type": "object",
                  "properties": {"query": {"type": "string", "description": "What to search for."},
                                 "k": {"type": "integer", "description": "How many paragraphs to return (default 5, at most 20)."}},
                  "required": ["query"]}

    # EMbedding model information 
    # TODO : Drive from config
    MODEL = "BAAI/bge-base-en-v1.5"
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "   # bge's instruction for queries
    
    def __init__(self, data_dir: Path, tokenizer) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer
        super().__init__(tokenizer)
        self.data_dir = Path(data_dir)
        self.corpus = [json.loads(line) for line in open(self.data_dir / "corpus.jsonl")]
        
        # Since we need to load weights here of the embedding generator keeping it in the job
        cache = str(Path.home() / "hf_dense") 
        self._enc_tok = AutoTokenizer.from_pretrained(self.MODEL, cache_dir=cache)
        self._enc = AutoModel.from_pretrained(self.MODEL, cache_dir=cache).cuda().eval().half()
        self._emb = torch.from_numpy(np.load(self.data_dir / f"dense_{self.MODEL.split('/')[-1]}.npy")).cuda()
        self._lock = threading.Lock()                       # one GPU encoder, many threads

    def scores(self, query: str) -> np.ndarray:
        """Calculate cosine similarity with all other documents, might require changes if lot of documents"""
        import torch
        with self._lock, torch.no_grad():
            # Requires lock because multiple threads can run it at same time and all are accessing enc_tok
            # Might remove in future with a workaround.
            x = self._enc_tok([self.QUERY_PREFIX + query], return_tensors="pt", truncation=True, max_length=512).to("cuda")
            q = torch.nn.functional.normalize(self._enc(**x).last_hidden_state[:, 0].float(), dim=-1)
        return (self._emb.float() @ q[0]).cpu().numpy()

    def _execute(self, args: dict) -> tuple[str, list[str], dict]:
        """ we need to return (output, content_keys, details). Currently same as BM25 Search, might require change later."""
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("search needs a 'query' text")

        k = max(1, min(20, int(args.get("k", 5)))) # If not given use 5 as default and max is 20 and min is 1
        hits = [int(i) for i in np.argsort(-self.scores(query))[:k]]
        pids = [self.corpus[i]["pid"] for i in hits] # Get the pids of the documents fetched
        # Output that will be given to the LLM
        output = "\n\n".join(f"[{self.corpus[i]['pid']}] {self.corpus[i]['title']}\n{self.corpus[i]['text']}" for i in hits)

        return output, pids, {"k": k, "pids": pids}

class GoldSearch(Tool):
    
    def __init__(self, bm25: BM25Search, hops: list[dict]) -> None:
        """ This tool is at task level and not at agent level, because for every task we need correct document and this can't be done
        at agent level as we need to maintain state then, hence we make this at task level, for every task we will have hops which tells
        us the correct document"""
        super().__init__(bm25.tokenizer)
        self.bm25 = bm25
        self.name = bm25.name
        self.description = bm25.description
        self.parameters = bm25.parameters
        
        # Mapping the pid to the row number (Required to map the corpus score when calling score)
        # TODO : Can optimize this as currently we will score every doc when we only require for say 2 docs.
        row = {c["pid"]: i for i, c in enumerate(bm25.corpus) if c["pid"] in {h["pid"] for h in hops}}

        level = []
        for h in hops:
            level.append(1 + max(level[n] for n in h["needs"]) if h["needs"] else 0)

        self.levels = {}          # level -> {corpus row of its gold paragraph: given?}
        for h, l in zip(hops, level):
            self.levels.setdefault(l, {})[row[h["pid"]]] = False
        self.gold = set(row.values())

        self.level = 0

    def finished(self) -> bool:
        return self.level == len(self.levels)

    def _execute(self, args: dict) -> tuple[str, list[str], dict]:
        """ Returns the correct document + k-1 top related documents """
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("search needs a 'query' text")
        k = max(1, min(20, int(args.get("k", 5))))
        scores = self.bm25.scores(query)

        # GEt the gold paragraph from the dataset
        # So you take the pid from the self.levels which is a dictionary of level and document ids
        # In case you have multiple documents at a single level, you need to see the score for each and take the highest score one
        # After you get it, mark that you used it and increase the level if all documents at that level are used
        left = [r for r, given in self.levels[self.level].items() if not given]
        pick = max(left, key=lambda r: scores[r])
        self.levels[self.level][pick] = True
        if all(self.levels[self.level].values()):
            self.level += 1

        # Now for the rest k-1, simply select top k-1 from scores. If the gold doc is there in k-1 take the rest k-1.
        fillers = [int(i) for i in np.argsort(-scores) if int(i) not in self.gold][:k - 1] if scores.max() > 0 else []
        hits = [pick] + fillers

        # Convert the doc to string. Passing self.finished as to know when to stop by the agent.
        corpus = self.bm25.corpus
        pids = [corpus[i]["pid"] for i in hits]
        output = "\n\n".join(f"[{corpus[i]['pid']}] {corpus[i]['title']}\n{corpus[i]['text']}" for i in hits)
        return output, pids, {"k": k, "pids": pids, "gold_pid": corpus[pick]["pid"], "all_given": self.finished()}
    