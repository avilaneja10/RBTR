import json
import random
import re
import sqlite3
import time
from pathlib import Path
from typing import Tuple

from boe.datasets.base import Dataset
from boe.data_objects.task import Task, TaskScore

class BirdDataset(Dataset):
    name = "bird"
    def __init__(self, data_dir: Path, timeout_s: float=30):
        """ data_dir is the dev database where it has all the queries and gold answer 
        timeout_s is for a query max run time"""
        self.data_dir = Path(data_dir)
        self.timeout_s = timeout_s
        
    def get_system_prompt(self) -> str:
        """ System prompt passed at the start of each task """
        prompt = """You answer the user's question about a SQLite database by querying it with the tools.
Look at the tables you need, and check your query on the database before you answer.

When you are done, reply without calling a tool and give the query that answers the question in this exact format:
Final SQL: <one SQLite query>"""
        return prompt

    def load_tasks(self, n: int, seed: int) -> list[Task]:
        """ read the data dir and load the questions as tasks along with other details"""
        tasks = []
        for ex in json.loads((self.data_dir / "dev.json").read_text()):
            db_path = self.data_dir / "dev_databases" / ex["db_id"] / f"{ex['db_id']}.sqlite"
            # Adding question + Hint as the direct task question if available
            question = ex["question"] + "\nEvidence: " + ex["evidence"] if ex["evidence"] else ex["question"]
            tasks.append(Task(id=f"bird_dev_{ex['question_id']}",
                              question=question,
                              gold=ex["SQL"],
                              meta={"db_id": ex["db_id"], "db_path": str(db_path), "difficulty": ex["difficulty"]})
                        )

        # Now randomly select n keeping the distribution of difficulty same
        if n==0:
            # Base case if n=0 take all as per our convention
            return tasks

        by_level: dict[str, list[Task]] = {}
        for t in tasks:
            by_level.setdefault(t.meta["difficulty"], []).append(t)

        # Same logic as musique dataset
        # In by_level we have difficulty -> task
        # we calculate the percentage of each difficulty in sharfe
        # then we select the numbers of queries to take from each difficurly
        # since it's rounded there would be some remaining so we select those
        share = {d: n * len(g) / len(tasks) for d, g in by_level.items()}
        take = {d: int(s) for d, s in share.items()}
        for d in sorted(share, key=lambda d: share[d] - take[d], reverse=True)[:n - sum(take.values())]:
            take[d] += 1

        rng = random.Random(seed)
        return [t for d in sorted(by_level) for t in rng.sample(by_level[d], take[d])]

    
    def evaluate(self, task: Task, final_answer: str | None) -> TaskScore:
        """ Here we will have execution accuracy as the only metric. In prediction of TaskScore we will store 
        the sql query predicted by the agent."""
        prediction = self._extract_sql(final_answer)
        metrics = {"ex": 0.0, "pred_error": None, "gold_error": None} # Adding errors also for debugging
        gold_rows = self._run(task.meta["db_path"], task.gold)
        # If gold_rows is only string means error came so we will simply mark it as error at gold level
        if isinstance(gold_rows, str):
            metrics["gold_error"] = gold_rows
        # If prediction is empty no SQL produced by the agent
        elif prediction is None:
            metrics["pred_error"] = "no 'Final SQL:' line"
        else:
            pred_rows = self._run(task.meta["db_path"], prediction)
            if isinstance(pred_rows, str):
                metrics["pred_error"] = pred_rows
            elif set(pred_rows) == set(gold_rows):
                metrics["ex"] = 1.0
        return TaskScore(id=task.id, prediction=prediction, correct=metrics["ex"] == 1.0, metrics=metrics)

    def _extract_sql(self, text : str | None) -> str:
        """ This functions extract the SQL from the text output by the agent in the last step """
        found = re.findall(r"final\s*sql\s*:\s*(.+)", text or "", re.I | re.S)
        if not found:
            return None
        sql = found[-1].strip().strip("`").strip()
        if sql.lower().startswith("sql"):                  # a ```sql fence leaves "sql" at the start
            sql = sql[3:].strip()
        return sql or None

    def _run(self, db_path: str, sql: str) -> list[Tuple] | str:
        """ Run the sql query on the database and reutrn the result, in case of error return str else list of tuple """
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        deadline = time.monotonic() + self.timeout_s
        conn.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
        try:
            return conn.execute(sql).fetchall()
        except sqlite3.Error as e:
            return "timeout" if time.monotonic() > deadline else f"{type(e).__name__}: {e}"
        finally:
            conn.close()