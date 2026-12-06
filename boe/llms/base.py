from abc import ABC, abstractmethod
from boe.data_objects.llm import LLMResponse

class LLM(ABC):
    name: str # Model name
    
    @abstractmethod
    def generate(self, messages: list[dict], tools: list[dict], seed: int | None = None) -> LLMResponse:
        """
        Takes in messages and tools to get the LLM response. Basically this function is responsible
        for calling the LLM. seed is required sometimes when you want a different response than your
        previous response
        """

class ContextFullError(Exception):
    """ While calling LLM the context can be exhausted, in that case the function should raise this exception.
    We can catch this and cluster them for further analysis"""

class LLMCallError(Exception):
    """ Any other LLM call error goes here in this class. Example timeout or server error etc."""