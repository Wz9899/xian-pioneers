# -*- coding: utf-8 -*-
"""graph — 把 W4 的手写循环换成 Workflow Graph（LangGraph）。

图的形状：

    START → validate_input ──(非法)──→ END
                 │
                 ▼
              agent ◀──────────────┐
             ╱     ╲               │
      (有工具)      (无工具)        │
        ▼             ▼            │
      tools     validate_output    │
        │             │            │
    (有预算)      (需重答)──────────┘
        │             │
        └──→ agent    └──→ END
"""
from graph.state import AgentState, initial_state          # noqa: F401
from graph.builder import build_graph                      # noqa: F401
from graph.runner import GraphAgent                        # noqa: F401

__all__ = ["AgentState", "initial_state", "build_graph", "GraphAgent"]
