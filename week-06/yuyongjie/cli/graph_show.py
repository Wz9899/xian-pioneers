# -*- coding: utf-8 -*-
"""graph_show.py — 把图的结构打出来（给截图和文档用）。

    D:\\local\\llm6\\.venv\\Scripts\\python.exe cli\\graph_show.py
"""
import argparse
import sys

import _bootstrap          # noqa: F401
import console_io


def main():
    console_io.setup()

    import engine as engine_mod
    engine_mod.ensure_graph_runtime()

    parser = argparse.ArgumentParser(description="打印图结构")
    parser.add_argument("--plan", action="store_true", help="打印规划图（Plan-and-Execute）")
    args = parser.parse_args()

    import engine as engine_mod
    engine_mod.ensure_graph_runtime()

    if args.plan:
        from graph.plan_graph import PlanGraph
        info = PlanGraph.__new__(PlanGraph).describe()
        title = "规划图 Plan-and-Execute"
    else:
        from graph.builder import describe
        info = describe()
        title = "Agent Workflow Graph（ReAct）"

    print()
    print("═" * 70)
    print("  " + title)
    print("═" * 70)
    print("  节点：")
    for name in info["nodes"]:
        print("    ○ " + name)
    print()
    print("  边：")
    for edge in info["edges"]:
        print("    → " + edge)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
