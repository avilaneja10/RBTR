from dataclasses import dataclass, field

@dataclass
class ToolResult:
    """ Corresponding to one tool call output. A tool call should return this. """
    output: str                 # The output of the tool
    response_tokens: int        # The token length of output. Might be helpful in bifurcating cases when tool calls are large
    latency_s: float            # Time taken by the tool to run
    content_keys: list[str]  # This is an important parameter when we have stop rule, this is the key on which we can compare things to say whether they have occurred previously or not. For eg. in BM25 tool we will get documents and pids list can be the content keys for each document
    error : str | None = None # set if the call failed; the error text is also the observation
    details: dict = field(default_factory=dict)   # anything else tool-specific, saved for the analysis