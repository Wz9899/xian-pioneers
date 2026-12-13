# -*- coding: utf-8 -*-
"""plan_demo.py — 规划图 vs ReAct 图的同一任务对照。

    python cli\\plan_demo.py                 # 只跑规划图
    python cli\\plan_demo.py --compare       # 再跑一遍 ReAct，出对比表

规划图的形状（对应《Agentic AI》规划模式）：

    START → planner → executor* → reflector → (planner | finalize) → END
"""
import argparse
import json
import os
import sys

import _bootstrap          # noqa: F401
import console_io
import engine as engine_mod
import llm
import taskdata          # noqa: F401 — 注册任务工具
import tools
from paths import PROJECT_ROOT

DEFAULT_GOAL = (
    "查我所有逾期的任务，按优先级排一个「三天内补完」的计划，"
    "并说明每天具体做什么。"
)

# 演示只给只读工具：规划图会自己编排步骤，不能让它顺手改数据
READ_ONLY = {"my_checklist", "list_my_tasks", "get_current_time", "pending_reminders"}


def show_event(kind, payload):
    if kind == "plan":
        tag = "重规划" if payload.get("replanned") else "规划"
        print("\n  [{0}] {1} 步：".format(tag, len(payload.get("steps") or [])))
        for index, step in enumerate(payload.get("steps") or [], 1):
            print("     {0}. {1}".format(index, step))
    elif kind == "step":
        print("\n  [执行] 第 {0}/{1} 步：{2}".format(
            payload.get("index"), payload.get("total"), payload.get("step")))
    elif kind == "step_done":
        print("          → " + (payload.get("result") or "")[:100])
    elif kind == "reflect":
        mark = "✓ 通过" if payload.get("done") else "✗ 需要改进"
        print("\n  [评审] {0}：{1}".format(mark, (payload.get("critique") or "")[:100]))


def main():
    console_io.setup()
    engine_mod.ensure_graph_runtime()

    parser = argparse.ArgumentParser(description="规划图演示")
    parser.add_argument("goal", nargs="?", default=DEFAULT_GOAL)
    parser.add_argument("--compare", action="store_true", help="同时跑 ReAct 图做对比")
    parser.add_argument("--model", help="覆盖模型")
    args = parser.parse_args()

    from graph.plan_graph import PlanGraph

    client = llm.from_env(os.path.join(PROJECT_ROOT, ".env"), model=args.model)
    if not client.api_key:
        print("缺少 API Key")
        return 2

    try:
        print()
        print("═" * 78)
        print("  目标：" + args.goal)
        print("═" * 78)

        # ---------------- 规划图
        print("\n【规划图 Plan-and-Execute】")
        planner = PlanGraph(
            client=client,
            tool_schemas=[item for item in tools.schemas("task")
                          if item["function"]["name"] in READ_ONLY],
            executor=tools.call,
            on_event=show_event)
        final = planner.run(args.goal)

        print("\n  最终回答：")
        for line in (final.get("answer") or "（无）").splitlines():
            print("    " + line)
        print("\n  统计：{0} 步 · {1} token · {2:.1f}s · 重规划 {3} 次".format(
            len(final.get("results") or []), final.get("tokens", 0),
            __import__("time").perf_counter() - final.get("started_at", 0),
            final.get("replan_count", 0)))
        if final.get("stop_reason") and final["stop_reason"] != "completed":
            print("  终止：{0}".format(final["stop_reason"]))

        # ---------------- ReAct 图
        if args.compare:
            print("\n【ReAct 图（W4 的循环）】")
            agent = engine_mod.create_agent(
                client, engine="graph", max_steps=8, live=False, profile="task")
            result = agent.run_result(args.goal)
            print("\n  最终回答：")
            for line in (result.answer or "（无）").splitlines():
                print("    " + line)
            print("\n  统计：{0}".format(result.summary()))

            print("\n" + "═" * 78)
            print("  对比")
            print("═" * 78)
            print("  {0:<24}{1:>10}{2:>10}{3:>12}".format(
                "方式", "步数", "token", "是否完成"))
            print("  " + "─" * 56)
            print("  {0:<24}{1:>10}{2:>10}{3:>12}".format(
                "Plan-and-Execute", len(final.get("results") or []),
                final.get("tokens", 0), "是" if final.get("answer") else "否"))
            print("  {0:<24}{1:>10}{2:>10}{3:>12}".format(
                "ReAct（W4 循环）", len(result.steps),
                result.usage.get("total_tokens", 0), "是" if result.ok else "否"))
            print()
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
