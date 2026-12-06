from dataclasses import dataclass, field

@dataclass
class ToolRequest:
    """The data object for the tool call asked by the LLM and the agent runs it"""
    tool: str # tool name
    args: dict # arguments provided by the model
    call_id : str # This is provided by the vllm or by us in case the tool call is from the reasoning tokens
    raw : str # the arguments exactly as written, for debugging
    parse_error: str | None = None   # set when the arguments could not be read; the tool is not run
    from_reasoning: bool = False     # True when the call was found inside the thinking, not the reply
    # THis is kept because for Qwen it is seen that in reasoning tokens it generally gives the tool call, which we need to
    # parse

@dataclass
class LLMResponse:
    """What the model returned for one call."""
    text: str                    # the visible reply; on the last turn it holds the final answer
    prompt_tokens: int           # Number of tokens given to the llm
    completion_tokens: int       # Number of tokens by the llm in output (Output tokens + reasoning tokens)
    latency_s: float
    reasoning: str = ""          # the thinking part (Qwen thinks before replying)
    finish_reason: str = ""      # Can be three things 1. stop : Finished normally 2. tool_calls : Called tool call 3. length : Ran out of space i.e. exhausted context window. Comes directly from vllm
    tool_requests: list[ToolRequest] = field(default_factory=list)   # empty when the model answered
    