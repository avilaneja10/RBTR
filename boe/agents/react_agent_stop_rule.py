import json

from boe.agents.base import Agent
from boe.data_objects.episode import Episode, Step
from boe.data_objects.task import Task
from boe.llms.base import LLM, ContextFullError, LLMCallError
from boe.tools.base import Tool
from boe.data_objects.tool import ToolResult

class ReactWithStopRuleAgent(Agent):
    STOP_MESSAGE = ("No tools are available any more. Answer now with what you have; if it is not enough, give your "
                "best guess. Give your answer in the format your instructions ask for.")
    def __init__(self, llm: LLM, system_prompt: str, n: int):
        self.llm = llm
        self.system_prompt = system_prompt
        self.n = n # Number of continuous similar calls resulting in similar output

    def run(self, task: Task, tools: list[Tool], max_steps: int) -> Episode:
        # Same as react agent
        ep = Episode(task=task)
        messages = [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": task.question}]
        by_name = {t.name: t for t in tools}

        # Stop rule introduction
        seen = {t.name: set() for t in tools} # Keep a set for each tool call, where the set will have the last toolresponses
        # This set will be used to see whether we are getting same tool outputs for subsequent n calls.

        stalled = {t.name: 0 for t in tools}         # its calls in a row that brought nothing new
        # Keeps the current stage about how many previous attempts leading to same output. If this exceeds n for any tool
        # we will disable it

        removed = set() # The tools that are removed

        while len(ep.steps) < max_steps:
            # Tools to provide to the agent
            offered = [t for t in tools if t.name not in removed]
            # If it is empty, we can provide the stop message that asks to give the answer
            if not offered:
                messages.append({"role": "user", "content": self.STOP_MESSAGE})

            # Same as React loop
            try:
                resp = self.llm.generate(messages, [t.schema() for t in offered])
            except ContextFullError:
                ep.stop_reason = "context_full"
                return ep
            except LLMCallError as e:
                ep.stop_reason, ep.error = "error", str(e)
                return ep

            step = Step(llm=resp)
            ep.steps.append(step)

            if resp.finish_reason == "length":
                ep.stop_reason = "context_full"
                return ep

            # So if we forced answer in this step, then despite getting any tool call from LLM
            # we will strictly cut off by reading the text and mark it as forced answer
            if not offered:                                  # NEW: the forced answer; any tool call in it is not run
                ep.final_answer, ep.stop_reason = resp.text, "forced_answer"
                return ep

            # Normal end case where agent gives the answer and is not forced
            if not resp.tool_requests:
                if resp.text.strip():
                    ep.final_answer, ep.stop_reason = resp.text, "answer"
                else:
                    ep.stop_reason = "empty_reply"
                return ep

            # Collect tool calls requested by LLM
            tool_calls = []
            for r in resp.tool_requests:
                tool_calls.append({"id": r.call_id, "type": "function",
                                   "function": {"name": r.tool, "arguments": json.dumps(r.args)}})
            messages.append({"role": "assistant", "content": resp.text, "tool_calls": tool_calls})

            # Now we need to run these tools and see the seen dict to understand how many tool calls responded
            # with similar answer
            got = {}
            # BUG1 : The agent was still calling the tool despite removing it from the prompt. 
            # The main reason was this was in its history. This issue happens when you have multiple
            # tools mostly because in a single tool case you simply ask to give answer.
            # BUG1 FIX : Whenever agent calls the previous tool which is removed, we will return that this tool
            # is not available.
            offered_names = {t.name for t in offered} # Tools available for this turn names
            # Run every tool and store the results in got which is a tool -> content_keys dict.
            # content_keys is basc
            for r in resp.tool_requests:
                tool = by_name[r.tool]
                # result = by_name[r.tool].run(r.args)
                if r.tool in offered_names:
                    result  = tool.run(r.args)
                else:
                    # BUG1 FIX : Return the text saying this is not available
                    text = f"Error: the {r.tool} tool is no longer available. Use the other tools or give your answer."
                    result = ToolResult(output=text,
                                        response_tokens=len(tool.tokenizer.encode(text, add_special_tokens=False)),
                                        latency_s=0.0, content_keys=[text], error=text)
                step.tool_results[r.call_id] = result
                messages.append({"role": "tool", "tool_call_id": r.call_id, "content": result.output})
                got.setdefault(r.tool, set()).update(result.content_keys)

            # Now lets update the seen rule
            for name, keys in got.items():
                if keys - seen[name]: # If the set keys has something different from already seen then we can start from 0
                    stalled[name] = 0
                else:
                    stalled[name] = stalled[name] + 1

                seen[name] = seen[name] | keys # Add to the set
                # If it is greater than the threshold add in the remove and in the next iteration it will
                # the LLM will not get this tool
                if stalled[name] >= self.n:
                    removed.add(name)

        ep.stop_reason = "step_limit"
        return ep
