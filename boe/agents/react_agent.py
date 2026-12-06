from boe.agents.base import Agent
from boe.data_objects.episode import Episode, Step
from boe.data_objects.task import Task
from boe.llms.base import LLM, ContextFullError, LLMCallError
from boe.tools.base import Tool

import json

class ReactAgent(Agent):
    def __init__(self, llm: LLM, system_prompt: str) -> None:
        self.llm = llm
        self.system_prompt = system_prompt

    def run(self, task: Task, tools: list[Tool], max_steps: int) -> Episode:
        ep = Episode(task=task)
        # Take the system prompt and task question
        messages = [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": task.question}]
        by_name = {t.name: t for t in tools} # A dictionary of name and the tool call because the LLM will give name
        tool_schemas = [t.schema() for t in tools]
        while len(ep.steps) < max_steps:
            try:
                resp = self.llm.generate(messages, tool_schemas)
            except ContextFullError:
                ep.stop_reason = "context_full" # The input had a large context that it overflowed.
                return ep
            except LLMCallError as e:      # can happen in case of timeouts or server error  
                ep.stop_reason, ep.error = "error", str(e)
                return ep

            step = Step(llm=resp)
            ep.steps.append(step)

            # Now a step can be last in two cases : 1. the agent gave the answer 2. context filled
            if resp.finish_reason == "length": # The reply that was generated from the LLM overflows the context.
                ep.stop_reason = "context_full"
                return ep

            # No tool calls so ideally an answer
            if not resp.tool_requests:
                if resp.text.strip():
                    ep.final_answer, ep.stop_reason = resp.text, "answer"
                else:
                    ep.stop_reason = "empty_reply"
                return ep

            # Add the reply and tools in the context again (without thinking as suggested by Qwen)
            # Append tool calls and response
            tool_calls = []
            for r in resp.tool_requests:
                tool_calls.append({
                    "id": r.call_id,                       # the tool's result is sent back with this same id
                    "type": "function",
                    "function": {"name": r.tool, "arguments": json.dumps(r.args)},
                })
            messages.append({"role": "assistant", "content": resp.text, "tool_calls": tool_calls})

            # Run all tools
            for r in resp.tool_requests:
                tool = by_name[r.tool]
                result = tool.run(r.args)
                step.tool_results[r.call_id] = result
                messages.append({"role": "tool", "tool_call_id": r.call_id, "content": result.output})
            
        ep.stop_reason = "step_limit"
        return ep
            