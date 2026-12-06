from boe.llms.base import LLM, ContextFullError, LLMCallError
from boe.data_objects.llm import ToolRequest, LLMResponse

import openai
import json
import re
import uuid
import time

class VllmLLM(LLM):
    def __init__(self, name:str, base_url:str, temperature: float = 0.6, top_p: float = 0.95, top_k: int = 20,
                 min_p: float = 0.0, seed: int = 0, thinking: bool = True, timeout_s: float = 600.0) -> None:
        """ The arguments are the standard arguments for any LLM, seed is a little different, this is for reproducibility
        """
        self.name = name
        self.base_url = base_url
        self.temperature, self.top_p, self.top_k, self.min_p = temperature, top_p, top_k, min_p
        self.seed = seed
        self.thinking = thinking
        # Private object as we don't want to expose
        # Generally openai api has max_retries=2 which means if any issue happens through server we will retyr two
        # times before giving response but it detalys a lot so keeping it to 0
        self._client = openai.OpenAI(base_url=base_url, api_key="EMPTY", timeout=timeout_s, max_retries=0)

    def generate(self, messages: list[dict], tools: list[dict], seed: int | None = None) -> LLMResponse:
        # Setting up the request for the VLLM
        request = dict(
            model=self.name,
            messages = messages,
            temperature=self.temperature,
            top_p=self.top_p,
            seed=self.seed if seed is None else seed,
            extra_body=dict(top_k=self.top_k, min_p=self.min_p)
        )
        # Explicitly turn off thinking if asked
        if not self.thinking:
            request["extra_body"]["chat_template_kwargs"] = {"enable_thinking": False}

        # Add tools
        if tools:
            request["tools"] = tools

        start = time.perf_counter()
        # CALL THE VLLM SERVER
        try:
            resp = self._client.chat.completions.create(**request)
        except openai.BadRequestError as e:
            if "context" in str(e).lower():                                   # longer than the model's context
                raise ContextFullError(str(e)) from e
            raise LLMCallError(str(e)) from e
        except Exception as e:                                                # timeout, server error, ...
            raise LLMCallError(f"{type(e).__name__}: {e}") from e
        latency_s = time.perf_counter() - start

        ### NOW PARSE the response to the data object LLMResponse
        choice = resp.choices[0]
        text = choice.message.content or ""
        reasoning = (choice.message.model_extra or {}).get("reasoning") or ""   # vLLM puts the thinking here

        # Get the tool calls if any
        requests = [self._to_request(tc) for tc in choice.message.tool_calls or ()]

        # Sometimes with Qwen, it doesn't explicitly gives tool call in the final response but is embed in the thinking tokens
        # So we extract from there too. This is just the failure of model that is being  handled here
        if not requests:
            if reasoning and "<tool_call>" in reasoning:
                requests = [self._extract_tool_call(reasoning)]
                
        return LLMResponse(text=text,
                           prompt_tokens=resp.usage.prompt_tokens,
                           completion_tokens=resp.usage.completion_tokens,
                           latency_s=latency_s,
                           reasoning=reasoning,
                           finish_reason=choice.finish_reason or "",
                           tool_requests=requests)
    @staticmethod
    def _to_request(tool_call) -> ToolRequest:
        """ Converts VLLM tool call to our data object """
        raw = tool_call.function.arguments or ""
        try:
            args = json.loads(raw) if raw else {}
            error = None if isinstance(args, dict) else "arguments must be a JSON object"
        except json.JSONDecodeError as e:
            args, error = {}, f"arguments are not valid JSON: {e}"
        return ToolRequest(tool=tool_call.function.name,
                           args=args if error is None else {},
                           call_id=tool_call.id,
                           raw=raw,
                           parse_error=error)

    @staticmethod
    def _extract_tool_call(tokens: str) -> ToolRequest:
        """ Extract tool call from the reasoning as Vllm parser doesn't extract that. There are issues with this extraction
        Currently it only takes the latest call."""
        block = tokens.rsplit("<tool_call>", 1)[1]
        call_id = f"call-{uuid.uuid4().hex[:12]}"
        name = re.search(r"<function=([^>\s]+)>", block)

        if not name:
            return ToolRequest(tool="", args={}, call_id=call_id, raw=block, from_reasoning=True,
                               parse_error="tool call could not be read; use the format "
                                           "<function=name><parameter=arg>value</parameter></function>")
        args = {}
        for key, value in re.findall(r"<parameter=([^>\s]+)>(.*?)</parameter>", block, re.S):
            value = value.strip()
            try:
                args[key] = json.loads(value)        # numbers like 10 become 10, not "10"
            except json.JSONDecodeError:
                args[key] = value                    # plain text stays text
        return ToolRequest(tool=name.group(1), args=args, call_id=call_id, raw=block, from_reasoning=True)
        
    