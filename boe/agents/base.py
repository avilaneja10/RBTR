from boe.data_objects.task import Task
from boe.tools.base import Tool
from boe.data_objects.episode import Episode

from abc import ABC, abstractmethod

class Agent(ABC):
    @abstractmethod
    def run(self, task: Task, tools: list[Tool], max_steps: int) -> Episode:
        """Solve one task with these tools, in at most max_steps LLM calls, and return its full Episode."""