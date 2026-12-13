# -*- coding: utf-8 -*-
"""builder — 把节点和边组装成图，然后 compile()。

这一层只做结构，不写业务逻辑：改图结构只需要改这里。
"""
from langgraph.graph import END, START, StateGraph

from graph.nodes import (make_agent_node, make_tools_node, make_validate_input,
                         make_validate_output)
from graph.routing import (route_after_agent, route_after_input,
                           route_after_output, route_after_tools)
from graph.state import AgentState

# 图的节点名（selftest 与文档都引用它，别随手改）
NODES = ("validate_input", "agent", "tools", "validate_output")


def build_graph(ctx, recursion_limit=100):
    """构造并编译 Agent 图。返回可直接 .invoke(state) 的 CompiledGraph。"""
    graph = StateGraph(AgentState)

    graph.add_node("validate_input", make_validate_input(ctx))
    graph.add_node("agent", make_agent_node(ctx))
    graph.add_node("tools", make_tools_node(ctx))
    graph.add_node("validate_output", make_validate_output(ctx))

    graph.add_edge(START, "validate_input")
    graph.add_conditional_edges(
        "validate_input", route_after_input, {"agent": "agent", "end": END})
    graph.add_conditional_edges(
        "agent", route_after_agent,
        {"tools": "tools", "output": "validate_output", "end": END})
    graph.add_conditional_edges(
        "tools", route_after_tools, {"agent": "agent", "end": END})
    graph.add_conditional_edges(
        "validate_output", route_after_output, {"agent": "agent", "end": END})

    return graph.compile()


def describe():
    """返回图的结构描述，给文档和自检用。"""
    return {
        "nodes": list(NODES),
        "edges": [
            "START → validate_input",
            "validate_input → agent | END",
            "agent → tools | validate_output | END",
            "tools → agent | END",
            "validate_output → agent | END",
        ],
    }
