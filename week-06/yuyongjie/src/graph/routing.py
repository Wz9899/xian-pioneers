# -*- coding: utf-8 -*-
"""routing — 条件边。

W4 的控制流是 `if ...: return`（在循环里）和 `continue`（进入下一轮）。
在图里这些判断必须显式写成路由函数：**函数的返回值决定下一条边**。

三个路由函数对应 W4 的三处判断：
- route_after_agent  : 有工具调用？有预算？→ tools / validate_output / END
- route_after_tools  : 出错没？→ END / 回 agent
- route_after_output : 空回答重试？→ 回 agent / END
"""


def route_after_input(state):
    return "end" if state.get("stop_reason") else "agent"


def route_after_agent(state):
    if state.get("stop_reason"):
        return "end"
    if state.get("pending"):
        return "tools"
    return "output"


def route_after_tools(state):
    if state.get("stop_reason"):
        return "end"
    return "agent"


def route_after_output(state):
    if state.get("stop_reason"):
        return "end"
    return "agent"
