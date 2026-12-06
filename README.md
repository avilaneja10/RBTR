# RBTR: Redundancy-Based Tool Removal

LLM agents keep calling tools even after they have what they need to answer. RBTR is a simple fix for this. For
every tool we keep track of what it has returned. If a tool call brings back nothing new, we count it as a
redundant call, and once a tool has N redundant calls in a row we remove it from the agent's tool list. When no
tools are left, the agent has to answer. We use N=1.

There is no training and no change to the prompt, so it can be added on top of any ReAct agent.

## Results

On MuSiQue, RBTR uses 2.3 to 6.6 times fewer tokens than ReAct, with accuracy close to ReAct. The LowerBound
agent is the same agent, but every search returns the paragraph it needs for the next hop, so it shows the
minimum tokens needed to answer.

![MuSiQue results](figures/main_musique.png)

On BIRD (text-to-SQL), RBTR saves 14% to 34% of the tokens with the same accuracy.

![BIRD results](figures/main_bird.png)

All numbers are on held-out questions, averaged over three seeds.

## What is in this repo

- `boe/` has the agents, tools, datasets and the vLLM client. RBTR is in `boe/agents/react_agent_stop_rule.py`
  and the LowerBound agent is in `boe/agents/lower_bound_agent.py`.
- `scripts/run.py` runs one experiment from a config file.
- `scripts/build_corpus.py` builds the MuSiQue search collection and BM25 index.
- `scripts/serve_qwen.sh` starts the vLLM server, and `scripts/setup_env.sh` makes the Python environment.
- `configs/` has one sample config.
- `FinalCharts.ipynb` makes the figures.

We have not added the run outputs (`runs/`), since they are around 2.6 GB. So the notebook will only work after
you run the experiments yourself.

## How to run

**1. Set up the environment.** We used vLLM 0.17.0 on an H200 GPU.

```bash
pip install -r requirements.txt
```

`scripts/setup_env.sh` does the same and also installs `flashinfer-jit-cache`, which vLLM needs on machines
without `nvcc`. Some paths in the shell scripts point to our cluster, so change them to yours.

**2. Get the data.**

- MuSiQue: download the dev file `musique_ans_v1.0_dev.jsonl` from the
  [MuSiQue repo](https://github.com/StonyBrookNLP/musique) and put it in `data/musique/`. Then set `DATA` at the
  top of `scripts/build_corpus.py` to this folder and run:

  ```bash
  python scripts/build_corpus.py
  ```

  This puts all the dev paragraphs into one collection, builds the BM25 index and saves the gold hops of every
  question.

- BIRD: download the dev set from [the BIRD site](https://bird-bench.github.io/) and set `data` in your config to
  the folder with `dev.json` and `dev_databases/`.

**3. Start the model server.**

```bash
bash scripts/serve_qwen.sh                              # Qwen3.5-4B on port 8000
MODEL=Qwen/Qwen3.5-27B bash scripts/serve_qwen.sh       # another Qwen3.5 model
```

**4. Run an experiment.** Run this from the repo root:

```bash
python scripts/run.py configs/musique_rbtr_qwen3.5-4b.toml --n 20    # quick test on 20 questions
python scripts/run.py configs/musique_rbtr_qwen3.5-4b.toml           # all questions
```

The traces are saved in `runs/<name>/traces.jsonl`. To run plain ReAct or the LowerBound agent, copy the config
and change `type` under `[agent]` to `react` or `lower_bound`. To try another redundancy limit, change `n`.
