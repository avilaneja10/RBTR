from dataclasses import dataclass

@dataclass
class Task:
    """This represents one atomic task given to the agent. Eg. What is the capital of US? Now to succeed on one task agent
    might take multiple steps etc. which will be stored in the episode."""
    id: str                      # used to match the same task in the ReAct run and the LowerBound run
    question: str                # the only thing the LLM sees
    gold: str                    # The gold answer corresponding to the task [not provided to the agent]
    meta: dict                   # Any kind of dataset can have it's own metadata like BIRD can have db id, musique can have gold path, one can store that here.
    

@dataclass
class TaskScore:
    """ This is the score calculated based on the agent response after completing one task, so it contains the task id, what the agent 
    predicted and the corresponding score. This score can be anything, like a binary yes or no, some F1 score etc. This is provided by the
    dataset file """
    id : str             # What is the task id to map it to task id
    prediction : str | None # What is the prediction by any agent
    correct: bool # 1 if correct 0 if wrong
    metrics : dict # Other metrics like F1, maybe some other score can be stored here.