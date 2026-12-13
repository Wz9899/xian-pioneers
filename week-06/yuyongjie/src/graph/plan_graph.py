# -*- coding: utf-8 -*-
"""plan_graph — Plan-and-Execute 规划图（对应《Agentic AI》规划模式）。

和 W4 的 ReAct 图的区别：

    ReAct:        agent ⇄ tools          （边想边做，计划隐含在对话里）
    Plan-Execute: planner → executor* → reflector → (planner | finalize)

    * executor 每个计划步骤执行一次，内部复用 ReAct 子循环

图的形状：

    START → planner ──▶ executor ──(还有步骤)──▶ executor
              ▲              │
              │              └──(步骤做完)──▶ reflector
              │                                  │
              └────────(需要重规划)───────────────┤
                                                 └──(通过)──▶ finalize → END
"""
import json
import time
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

import llm
import prompts
from loop import LoopConfig

PLANNER_PROMPT = """你是任务规划器。把目标拆成 3~6 个可执行的步骤。

目标：{goal}

要求：
1. 每步是一句具体动作，能看出要做什么（用到工具就写明）；
2. 步骤之间有依赖时，按顺序排；
3. 不要写「思考」「分析」这种空步骤。
4. 只输出 JSON：{{"steps": ["步骤一", "步骤二"]}}"""

REPLAN_PROMPT = """你是任务规划器，现在需要**重规划**。

目标：{goal}

上一版计划：
{old_plan}

已完成的结果：
{results}

反思意见：{critique}

请输出修正后的剩余步骤（已经完成的不要重复）。
只输出 JSON：{{"steps": ["..."]}}"""

EXECUTOR_PROMPT = """你是执行器，只负责完成**当前这一步**。

总目标：{goal}

完整计划：
{plan_text}

已完成：
{results_text}

当前第 {index} 步：{step}

要求：
1. 只做这一步，不要越界做后面的步骤；
2. 需要数据就调用工具，不要编造；
3. 完成后用 1~2 句话说明这一步得到的结果。"""

REFLECT_PROMPT = """你是评审员，判断计划是否已经完成目标。

目标：{goal}

计划与结果：
{results_text}

判断：
- 结果是否足以回答目标？
- 还有没有遗漏的关键步骤？

只输出 JSON：{{"done": true, "critique": "还缺什么，或一句话确认完成"}}"""

FINALIZE_PROMPT = """根据下面的执行结果，给用户一个完整回答。

目标：{goal}

执行结果：
{results_text}

要求：先给结论，再列依据；不要编造结果里没有的内容。"""


class PlanState(TypedDict, total=False):
    goal: str
    plan: list
    step_index: int
    results: list          # [{"step": str, "result": str}]
    critique: str
    replan_count: int
    done: bool
    answer: str
    tokens: int
    started_at: float
    stop_reason: str
    trace: list


def _json(text):
    payload = prompts.extract_json(text or "") or {}
    return payload


class PlanGraph:
    """规划图。对外只需要 run(goal) -> dict。"""

    def __init__(self, client, tool_schemas, executor, config=None,
                 on_event=None, max_replan=2, max_step_rounds=3):
        self.client = client
        self.tool_schemas = tool_schemas or []
        self.executor = executor
        self.config = config or LoopConfig()
        self.on_event = on_event
        self.max_replan = max_replan
        self.max_step_rounds = max_step_rounds
        self.app = self._build()

    # ------------------------------------------------------------ 事件

    def _emit(self, kind, **payload):
        if self.on_event:
            self.on_event(kind, payload)

    # ------------------------------------------------------------ 节点

    def _chat(self, system, user, max_tokens=800):
        response = self.client.chat(
            [{"role": "system", "content": system},
             {"role": "user", "content": user}],
            temperature=0, max_tokens=max_tokens)
        usage = response.get("usage") or {}
        return response.get("content") or "", usage.get("total_tokens") or 0

    def _plan_text(self, plan):
        return "\n".join("{0}. {1}".format(i + 1, step) for i, step in enumerate(plan))

    def _results_text(self, results):
        if not results:
            return "（还没有）"
        return "\n".join("- 第{0}步「{1}」→ {2}".format(
            i + 1, item["step"], item["result"]) for i, item in enumerate(results))

    def planner(self, state):
        if state.get("replan_count", 0) > 0:
            prompt = REPLAN_PROMPT.format(
                goal=state["goal"], old_plan=self._plan_text(state.get("plan") or []),
                results=self._results_text(state.get("results") or []),
                critique=state.get("critique") or "（无）")
        else:
            prompt = PLANNER_PROMPT.format(goal=state["goal"])

        try:
            content, tokens = self._chat("你是严谨的任务规划器。", prompt)
        except llm.LLMError as exc:
            return {"stop_reason": "model_error", "answer": "", "critique": str(exc)}

        steps = [str(item).strip() for item in (_json(content).get("steps") or [])
                 if str(item).strip()][:4]          # 最多 4 步，控制成本
        if not steps:
            return {"stop_reason": "invalid_output", "answer": "",
                    "critique": "规划器没有给出步骤"}

        plan = steps
        results = state.get("results") or []
        if state.get("replan_count", 0) > 0:
            # 重规划：保留已完成，只替换剩余步骤
            plan = list(state.get("plan") or [])[:len(results)] + steps

        self._emit("plan", steps=plan, replanned=bool(state.get("replan_count")))
        return {
            "plan": plan,
            "step_index": len(results),
            "tokens": state.get("tokens", 0) + tokens,
            "trace": list(state.get("trace") or []) + [
                ("plan", "重新规划：{0} 步".format(len(steps))
                 if state.get("replan_count") else "规划 {0} 步".format(len(steps)))],
        }

    def executor_node(self, state):
        plan = state.get("plan") or []
        index = state.get("step_index", 0)
        if index >= len(plan):
            return {}

        step = plan[index]
        self._emit("step", index=index + 1, total=len(plan), step=step)

        instruction = EXECUTOR_PROMPT.format(
            goal=state["goal"], plan_text=self._plan_text(plan),
            results_text=self._results_text(state.get("results") or []),
            index=index + 1, step=step)

        result, tokens = self._run_react(instruction)
        results = list(state.get("results") or []) + [{"step": step, "result": result}]
        self._emit("step_done", index=index + 1, result=result[:120])

        return {
            "results": results,
            "step_index": index + 1,
            "tokens": state.get("tokens", 0) + tokens,
            "trace": list(state.get("trace") or []) + [
                ("step", "第{0}步：{1}".format(index + 1, result[:60]))],
        }

    def reflector(self, state):
        prompt = REFLECT_PROMPT.format(
            goal=state["goal"], results_text=self._results_text(state.get("results") or []))
        try:
            content, tokens = self._chat("你是严格的评审员。", prompt)
        except llm.LLMError as exc:
            return {"done": True, "critique": "评审失败：{0}".format(exc),
                    "stop_reason": "model_error"}

        payload = _json(content)
        done = bool(payload.get("done"))
        critique = str(payload.get("critique") or "").strip()
        self._emit("reflect", done=done, critique=critique)

        replan = state.get("replan_count", 0)
        update = {
            "done": done,
            "critique": critique,
            "tokens": state.get("tokens", 0) + tokens,
            "trace": list(state.get("trace") or []) + [
                ("reflect", ("通过" if done else "不通过") + "：" + critique[:60])],
        }
        if not done:
            if replan >= self.max_replan:
                update["stop_reason"] = "budget_exceeded"
                update["critique"] = critique + "（重规划次数已达上限）"
            else:
                update["replan_count"] = replan + 1
        return update

    def finalize(self, state):
        prompt = FINALIZE_PROMPT.format(
            goal=state["goal"], results_text=self._results_text(state.get("results") or []))
        try:
            content, tokens = self._chat("你是严谨的助理。", prompt)
        except llm.LLMError as exc:
            return {"stop_reason": "model_error", "answer": str(exc)}

        self._emit("final", content=content)
        return {
            "answer": content.strip(),
            "tokens": state.get("tokens", 0) + tokens,
            "stop_reason": state.get("stop_reason") or "completed",
        }

    # ------------------------------------------------------------ 子循环

    def _run_react(self, instruction):
        """一步内部复用 ReAct 图（W4 的循环），这就是「子图」的用法。"""
        from graph.runner import GraphLoop

        messages = [{"role": "system",
                     "content": "你是执行器。只完成当前这一步，需要数据就调用工具。"}]
        loop = GraphLoop(
            client=self.client, messages=messages,
            tool_schemas=self.tool_schemas, tool_executor=self.executor,
            config=LoopConfig(max_steps=self.max_step_rounds,
                              max_tokens=min(self.config.max_tokens, 6000)),
            on_event=None)
        result = loop.run(instruction)
        answer = result.answer if result.ok else "（这一步未完成：{0}）".format(
            result.reason_text)
        return answer, result.usage.get("total_tokens", 0)

    # ------------------------------------------------------------ 图

    def _build(self):
        graph = StateGraph(PlanState)
        graph.add_node("planner", self.planner)
        graph.add_node("executor", self.executor_node)
        graph.add_node("reflector", self.reflector)
        graph.add_node("finalize", self.finalize)

        graph.add_edge(START, "planner")
        graph.add_conditional_edges("planner", _after_planner,
                                    {"executor": "executor", "end": END})
        graph.add_conditional_edges("executor", _after_executor,
                                    {"executor": "executor", "reflector": "reflector"})
        graph.add_conditional_edges("reflector", _after_reflector,
                                    {"planner": "planner", "finalize": "finalize",
                                     "end": END})
        graph.add_edge("finalize", END)
        return graph.compile()

    # ------------------------------------------------------------ 运行

    def describe(self):
        return {
            "nodes": ["planner", "executor", "reflector", "finalize"],
            "edges": [
                "START → planner",
                "planner → executor | END",
                "executor → executor（还有步骤）| reflector（步骤做完）",
                "reflector → planner（重规划）| finalize（通过）| END",
                "finalize → END",
            ],
        }

    def run(self, goal):
        state = PlanState(
            goal=goal, plan=[], step_index=0, results=[], critique="",
            replan_count=0, done=False, answer="", tokens=0,
            started_at=time.perf_counter(), stop_reason="", trace=[])
        final = self.app.invoke(state, config={"recursion_limit": 100})
        return final


def _after_planner(state):
    return "end" if state.get("stop_reason") else "executor"


def _after_executor(state):
    plan = state.get("plan") or []
    if state.get("step_index", 0) < len(plan):
        return "executor"
    return "reflector"


def _after_reflector(state):
    if state.get("stop_reason"):
        return "end"
    if state.get("done"):
        return "finalize"
    return "planner"
