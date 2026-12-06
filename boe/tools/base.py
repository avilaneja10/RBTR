from abc import ABC, abstractmethod
import time
from boe.data_objects.tool import ToolResult

class Tool(ABC):
    name: str                        # the name the LLM uses to call the tool
    description: str                 # what the LLM reads about the tool.
    parameters: dict                 # the arguments, as a JSON schema, so the LLM knows what to send

    def __init__(self, tokenizer) -> None:
        """ tokenizer is for counting the tokens that tool call produce, although it goes in the next iteration of prompt
        But this is just for separating if required in future"""
        self.tokenizer = tokenizer

    def schema(self) -> dict:
        """The tool as the LLM sees it (OpenAI function format). Built from name, description, parameters."""
        return {"type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}
        
    def run(self, args: dict) -> ToolResult:
        """ It uses _execute function which is the main implementation of tool, and then it uses tokenizer and other
        things to return in the ToolResult data object """
        start = time.perf_counter()
        try:
            output, content_keys, details = self._execute(args)
            error = None
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            output, content_keys, details = f"Error: {error}", [error], {}
        end = time.perf_counter()
        response_tokens = len(self.tokenizer.encode(output, add_special_tokens=False))
        time_taken = end - start
        return ToolResult(
                output = output,
                response_tokens = response_tokens,
                latency_s = time_taken,
                content_keys = content_keys,
                error = error,
                details = details
            )

    
    @abstractmethod
    def _execute(self, args: dict) -> tuple[str, list[str], dict]:
        """The tool's own work. Returns (output, content_keys, details)."""