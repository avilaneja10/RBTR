import json

from boe.agents.base import Agent
from boe.data_objects.episode import Episode, Step
from boe.data_objects.task import Task
from boe.llms.base import LLM, ContextFullError, LLMCallError
from boe.tools.base import Tool

class LowerBoundAgent(Agent):
    def __init__(self, llm: LLM, system_prompt: str) -> None:
        self.llm = llm
        self.system_prompt = system_prompt

    def run(self, task: Task, tools: list[Tool], max_steps: int) -> Episode:
        """Follow the gold path: one gold paragraph per turn for turns 1..H, then the answer turn H+1.

        Turns 1..H: the model gets the next gold paragraph whatever it wrote, so the path never depends on it:
          - one search: run it (GoldSearch puts the gold paragraph first, then BM25 fillers for its query);
          - several searches: run only the first, so one turn gives exactly one gold paragraph;
          - no search (it answered early, or wrote nothing): there is no tool call to answer, so the gold paragraph
            comes as a "Search results" user message, with fillers for the task's question.
        No extra LLM call is made, so the lower bound is exactly H search turns + 1 answer turn.

        Turn H+1 (all gold paragraphs given): one call, taken as it is.
          - It answers: that is the final answer. Case A.
          - It calls a tool: the call is saved but not run, and there is no final answer. Case B: the model did not
            stop even with every gold paragraph.
        Both end with stop_reason "gold_done"; Case A and Case B are told apart by whether there is a final answer.
        """
        
        ep = Episode(task=task)
        messages = [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": task.question}]
        # Only extract the gold tool
        gold = tools[0]                          # the task's GoldSearch, the only tool
        schemas = [gold.schema()]

        # Same react loop
        while len(ep.steps) < max_steps:
            try:
                resp = self.llm.generate(messages, schemas)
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

            # If the gold path is finished and we are H+1th step, so we need to jsut exit if we haven't for the final answer
            # This is H+1th hop
            if gold.finished():
                if resp.tool_requests:
                    ep.final_answer = None       # This is Case B
                else:
                    ep.final_answer = resp.text  # Case A
                ep.stop_reason = "gold_done"
                return ep

            # For turns 1..H we will give the gold paragraph irrespective of the LLM output
            # Case1 : When LLM only asked for documents use GoldSearchTool
            if resp.tool_requests:
                # It searched: run only its first search, with its own query.
                r = resp.tool_requests[0]
                call = {"id": r.call_id, "type": "function",
                        "function": {"name": r.tool, "arguments": json.dumps(r.args)}}
                messages.append({"role": "assistant", "content": resp.text, "tool_calls": [call]})
                result = gold.run(r.args)
                step.tool_results[r.call_id] = result
                messages.append({"role": "tool", "tool_call_id": r.call_id, "content": result.output})
            else:
                # Bad case when agent gave the final answer or didn't call the tool
                # Simply run it and add the content to the message and do a turn
                messages.append({"role": "assistant", "content": resp.text})
                result = gold.run({"query": task.question})
                step.tool_results["no_call"] = result
                messages.append({"role": "user", "content": "Search results:\n\n" + result.output})
        ep.stop_reason = "step_limit"
        return ep