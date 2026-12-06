import argparse
import json
import sys
import threading
import tomllib
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))                    # so "import boe" works when this file is run directly

from boe.agents.lower_bound_agent import LowerBoundAgent
from boe.agents.react_agent import ReactAgent
from boe.agents.react_agent_stop_rule import ReactWithStopRuleAgent
from boe.datasets.musique import MusiqueDataset
from boe.datasets.bird import BirdDataset
from boe.llms.vllm import VllmLLM
from boe.tools.search import BM25Search, DenseSearch, GoldSearch
from boe.tools.sql import ExecuteSQLTool, GetSchemaTool
    
def main():
    ## 1. Parse arguments command line
    
    p = argparse.ArgumentParser()
    p.add_argument("config", help="the experiment's .toml file")
    p.add_argument("--n", type=int, default=None, help="small test: run only this many tasks")
    args = p.parse_args()

    ## 2. Read config
    cfg = tomllib.load(open(args.config, "rb"))
    if args.n is not None: # If not presented in terminal commands use config one as default 
        cfg["dataset"]["n"] = args.n

    agent_cfg = cfg["agent"]

    ## 3. Initialization of dataset, agent, its tools and tokenizer for tool outputs
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    # LLM for the agent
    seed = cfg['model'].get("seed", 0)
    llm = VllmLLM(cfg["model"]["name"], cfg["model"]["base_url"], seed=seed)
    
    # LLM for the judge if judge is enabled
    judge = None
    if "judge" in cfg:
        judge = VllmLLM(cfg["judge"]["name"], cfg["judge"]["base_url"], temperature=0.0, thinking=False)

    data_dir = str(Path(cfg["dataset"]["data"]).expanduser())
    # If dataset is musique load it
    if cfg["dataset"]["name"] == "musique":
        dataset = MusiqueDataset(data_dir, judge)
    elif cfg["dataset"]["name"] == "bird":
        dataset = BirdDataset(data_dir)
    else:
        raise ValueError(f"unknown dataset {cfg['dataset']['name']!r}")

    prompt = dataset.get_system_prompt()

    # First level tool creaton in case of musique
    # Since Musique level tools are not dataset specific or task specific it is fine.
    if cfg["dataset"]["name"] == "musique":
        if agent_cfg.get("retriever", "bm25") == "dense":
            search = DenseSearch(cfg["dataset"]["data"], tokenizer)
        else:
            search = BM25Search(cfg["dataset"]["data"], tokenizer)

    # Get the agent [if lowerbound we can't use search we will use GoldSearch]
    if agent_cfg["type"] == "react":
        agent = ReactAgent(llm, prompt)
    elif agent_cfg["type"] == "react_stop_rule":
        agent = ReactWithStopRuleAgent(llm, prompt, agent_cfg["n"])
    elif agent_cfg["type"] == "lower_bound":
        agent = LowerBoundAgent(llm, prompt)
    else:
        raise ValueError(f"unknown agent type {agent_cfg['type']!r}")

    ## 4. Make the folder for runs where we will store episodes
    out = ROOT / "runs" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    traces = out / "traces.jsonl"
    config_file = out / "config.json"
    # Check if existent
    if traces.exists() and config_file.exists() and json.loads(config_file.read_text()) != cfg:
        sys.exit(f"{out} already has episodes made with a different config. Use another name.")
    config_file.write_text(json.dumps(cfg, indent=2))

    # If the tasks are already run to some extent parse them and identify which to run new
    done = set()
    if traces.exists():
        for line in open(traces):
            done.add(json.loads(line)["task"]["id"])
    todo = []
    for task in dataset.load_tasks(cfg["dataset"]["n"], cfg["dataset"]["seed"]):
        if task.id not in done:
            todo.append(task)
    print(f"{len(done)} already done, {len(todo)} to run -> {traces}", flush=True)

    # 4. Run them in threads.
    def one_task(task):
        """Runs in a thread: the task's tools, the agent's episode, and its score."""
        if cfg["dataset"]["name"] == "bird":
            tools = [GetSchemaTool(task.meta["db_path"], tokenizer), ExecuteSQLTool(task.meta["db_path"], tokenizer)]
        elif agent_cfg["type"] == "lower_bound":
            tools = [GoldSearch(search, task.meta["hops"])]
        else:
            tools = [search]
        ep = agent.run(task, tools, agent_cfg["max_steps"])
        ep.task_score = dataset.evaluate(task, ep.final_answer)
        return ep

    ## 5. Main step, run all tasks in threaded mode, might require to tune num_threads
    lock = threading.Lock()                      # one thread writes to the file at a time
    n_done = n_correct = 0
    with ThreadPoolExecutor(agent_cfg["threads"]) as pool:
        futures = []
        for task in todo:
            futures.append(pool.submit(one_task, task))
        for fut in as_completed(futures):
            ep = fut.result()
            with lock:
                with open(traces, "a") as f:
                    f.write(json.dumps(asdict(ep)) + "\n")
                n_done += 1
                n_correct += bool(ep.task_score.correct)
                tokens = 0
                for step in ep.steps:
                    tokens += step.llm.prompt_tokens + step.llm.completion_tokens
                print(f"[{n_done}/{len(todo)}] {ep.task.id} {ep.stop_reason} steps={len(ep.steps)} tokens={tokens} "
                      f"correct={ep.task_score.correct} (accuracy so far {n_correct / n_done:.2f})", flush=True)
    print("done", flush=True)

if __name__ == "__main__":
    main()