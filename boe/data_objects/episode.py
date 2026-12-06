from dataclasses import dataclass, field
from boe.data_objects.llm import LLMResponse
from boe.data_objects.tool import ToolResult
from boe.data_objects.task import Task, TaskScore
@dataclass
class Step: 
    """ THis is corresponding to a LLM call + tool call, so it will include llm response alog with the tools requested.
    Further we add the corresponding toolresponse in this which completes the step and using this data we can prepare for
    the next step"""
    llm : LLMResponse # Response coming from LLM
    tool_results : dict[str, ToolResult] = field(default_factory=dict) # Tool response after running the tools asked by the LLM, call_id -> ToolResult

@dataclass
class Episode:
    """ The whole path of the agent for one task. It contains the steps taken throughout the path and what is the final answer
    and the task score """
    task: Task # The corresponding task
    final_answer: str | None=None # What is the final answer by the agent
    steps: list[Step] = field(default_factory=list) # Steps
    stop_reason: str = "" # There can be multiple stop reasons, like 30 calls exhausted, got the answer, or llm response error
    error: str | None = None  # Error recording in case the llm response resulted in the error and agent will stop.
    task_score: TaskScore | None = None # This contains how to measure the task correctness