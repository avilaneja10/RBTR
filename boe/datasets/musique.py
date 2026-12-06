from boe.datasets.base import Dataset
from pathlib import Path
from boe.llms.vllm import VllmLLM
from boe.data_objects.task import Task, TaskScore

import json
import string
import re
import random

class MusiqueDataset(Dataset):
    name = "musique"
    
    def __init__(self, data_dir: Path, judge: VllmLLM | None) -> None:
        """ This is responsible for loading the jsons of the dataset. Further we are passing judge as the parameter here
        because, the evaluate function has fixed signature so we can't change that, hence this is the best place """
        self.gold_file = Path(data_dir) / "gold.jsonl"
        
        if not self.gold_file.exists():
            raise FileNotFoundError(f"{self.gold_file} not found; build it with scripts/build_corpus.py")
        
        self.judge = judge

    def get_system_prompt(self) -> str:
        """The system prompt that will be used before running any task of this dataset."""
        prompt = """You answer the user's question by searching a collection of Wikipedia paragraphs with the search tool.
Never answer from memory: find the facts in the paragraphs.

Before answering, check that the paragraphs you found support the answer.

When you are done, reply without calling a tool and give your answer in this exact format:
Final answer: <short answer>"""
        return prompt
         
    def load_tasks(self, n: int, seed: int) -> list[Task]:
        """ We make tasks as list by reading the gold file, this gold file is made usign build_corpus.py so it is a requirement
        We keep the question gold answer and the metadata which tells about the hops i.e. which gold path to be taken etc. """
        tasks = []
        for line in open(self.gold_file):
            row = json.loads(line)
            tasks.append(Task(id=row["id"], question=row["question"], gold=row["answer"],
                                   meta={"aliases": row["aliases"], "hops": row["hops"], "hop_type": row["hop_type"]}))

        # Now select n with the given seed
        # n=0 means all
        if n == 0:
            return tasks

        # Now we will divide the n into multiple nis so that we get the same distribution of hop as we have in original dataset
        by_type: dict[str, list[Task]] = {}
        for t in tasks:
            by_type.setdefault(t.meta["hop_type"], []).append(t)

        share = {h: n * len(g) / len(tasks) for h, g in by_type.items()}
        take = {h: int(s) for h, s in share.items()}

        # So int can do round up, hence out of say 200 we can get 197 distributed in the same manner but for the rest 3 we take the
        # left 3 in reverse order of leftovers . 
        for h in sorted(share, key=lambda h: share[h] - take[h], reverse=True)[:n - sum(take.values())]:
            take[h] += 1

        rng = random.Random(seed)
        # Now select as many tasks as we decided in take.
        return [t for h in sorted(by_type) for t in rng.sample(by_type[h], take[h])]

    def evaluate(self, task: Task, final_answer: str | None) -> TaskScore:
        """ For this dataset, we will return two metrics : 
            - Exact Match : It means that the final_answer is exactly same as task gold answer
            - LLMJudgeScore : It is 1 or 0, if the judge LLM thinks they are the same answer or not
        """
        prediction = self._extract_answer(final_answer)
        metrics = {"em": 0.0}
        
        golds = [task.gold] + task.meta["aliases"] # MuSique dataset gives aliases also which can match to give exact match as 1
        
        if prediction is not None:
            metrics["em"] = max(float(self._normalize(prediction) == self._normalize(g)) for g in golds)

        if self.judge is not None:
            metrics["judge_llm"] = self._ask_judge(task, final_answer)
            
        correct = metrics["judge_llm"] if self.judge is not None else metrics["em"] == 1.0
        return TaskScore(id=task.id, prediction=prediction, correct=correct, metrics=metrics)

    @staticmethod
    def _normalize(s: str) -> str:
        """Normalizung the string by convertinubg to lower case, removing a/an/the etc."""
        s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
        s = re.sub(r"\b(a|an|the)\b", " ", s)
        return " ".join(s.split())
        
    @staticmethod
    def _extract_answer(text : str | None) -> str | None:
        """ Agent can give text which contains the answer as per the prompt, so filter the answer based on the prompt """
        found = re.findall(r"final answer\s*:\s*(.+)", text or "", re.I)
        return found[-1].strip().strip("*").strip() if found else None

    def _ask_judge(self, task: Task, agent_response : str | None) -> bool:
        """ Ask the LLM as a judge whether agent_response is similar or same as gold_answer. 
        It will return 1 or 0 based on the decision taken by the llm as a judge"""
        if not agent_response or not agent_response.strip():
            return False

        # Define the LLM as a judge prompt
        prompt = """You check if a response answers a question correctly.
Question: {question}
Correct answer: {gold}
Aliases acceptable : {aliases}
Response: {response}

Rules:
- Say yes only if the response itself states the correct answer: the same person, place, thing, number or date.
- Differences in wording, format, units, number style (2 or two) or extra details are fine.
- Say no if the response names a different answer, only talks about related things without stating the correct
  answer, gives more than one answer, or gives only part of it (for example only the year when the answer is a full date).
Reply with one word: yes or no."""

        prompt = prompt.format(question=task.question, gold=task.gold , response=agent_response, aliases=task.meta['aliases'])
        resp = self.judge.generate([{"role": "user", "content": prompt}], [])
        return resp.text.strip().lower().startswith("yes")

    
        

        
        
        