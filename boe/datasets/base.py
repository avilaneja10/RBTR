from abc import ABC, abstractmethod
from tqdm import tqdm

from boe.data_objects.task import Task, TaskScore # Need to change this

class Dataset(ABC):
    name: str
    
    @abstractmethod
    def get_system_prompt(self) -> str:
        """The subclass has to define the system prompt for each dataset to pass to the agent."""

    @abstractmethod
    def load_tasks(self, n: int, seed: int) -> list[Task]:
        """At the start of the run it is responsible for loading all tasks in the list and return. Over each task
        the agent will run and respond which will be evaluated then. 
        
        NOTE : There might be requirement of initializing dataset, which currently is pushed to the constructor, so if someone
        wants to download datasets from online, it can be done in constructor. Not an ideal design but for experiments it is good
        enough."""

    @abstractmethod
    def evaluate(self, task: Task, final_answer: str | None) -> TaskScore:
        """This is an abstract function required to be implemented by the subclass. So, this takes the task and final answer
        of the agent and return score. One issue here is we are assuming final_answer to be string, is it true?"""

    def evaluate_all(self, tasks: list[Task], answers : list[str | None]) -> list[TaskScore]:
        """ Run evaluate on all, now if the evaluate uses LLM as a judge, use evaluate as it can be done in parallel to next task
        run else use this function at the end of all task"""
        scores = []
        for task, answer in zip(tqdm(tasks), answers, strict=True):
            score = self.evaluate(task, answer)
            scores.append(score)
        return scores