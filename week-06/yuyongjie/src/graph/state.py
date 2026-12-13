# -*- coding: utf-8 -*-
"""state — 图的状态。

W4 的循环把「步数 / token / 预算 / 终止原因」存在局部变量里；
在图里，这些必须变成 state 的字段，因为**节点之间只通过 state 通信**。

字段分三类：
- 会话：messages
- 预算与计数：steps / tool_calls / tokens / usage / started_at
- 控制：pending（本轮待执行的工具调用）/ stop_reason / error / content / answer
- 校验计数：invalid_streak / empty_streak / repeats
- 观测：step_log（等价于 W4 的 LoopResult.steps）
"""
from typing import TypedDict


class AgentState(TypedDict, total=False):
    # 会话
    messages: list
    raw_input: str

    # 预算与计数
    steps: int
    tool_calls: int
    tokens: int
    usage: dict
    started_at: float

    # 控制流
    pending: list          # 本轮 assistant 消息里的 tool_calls
    content: str
    answer: str
    stop_reason: str
    error: str

    # 校验计数
    invalid_streak: int
    empty_streak: int
    repeats: dict

    # 观测
    step_log: list


def initial_state(messages, user_text, started_at=None):
    """构造初始状态。messages 用副本，避免外部列表被节点原地修改。"""
    import time

    return AgentState(
        messages=list(messages),
        raw_input=user_text if isinstance(user_text, str) else "",
        steps=0,
        tool_calls=0,
        tokens=0,
        usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        started_at=started_at or time.perf_counter(),
        pending=[],
        content="",
        answer="",
        stop_reason="",
        error="",
        invalid_streak=0,
        empty_streak=0,
        repeats={},
        step_log=[],
    )
