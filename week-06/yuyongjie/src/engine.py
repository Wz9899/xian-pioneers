# -*- coding: utf-8 -*-
"""engine — 引擎选择的唯一入口。

为什么要单独一层：`graph` 依赖 langgraph（Python ≥3.11），而项目原来的
`.venv` 是 3.8。直接在 CLI 顶部 import 图模块，会在 3.8 上直接报错，
连 `--help` 都用不了。所以这里**延迟导入**，并且给出可执行的提示。
"""
import os


def create_agent(client, engine="legacy", **kwargs):
    """按引擎名创建 Agent。legacy = 手写循环，graph = LangGraph。"""
    if engine != "graph":
        from agent import Agent
        return Agent(client, **kwargs)

    # 3.8 里选了 graph：自动用专用解释器重跑整条命令
    ensure_graph_runtime()

    try:
        from graph.runner import GraphAgent
    except ImportError as exc:                     # langgraph 没装 / Python 太老
        raise RuntimeError(
            "图引擎不可用：{0}\n"
            "它需要 Python ≥3.11 + langgraph，请用：\n"
            "  D:\\local\\llm6\\.venv\\Scripts\\python.exe ...".format(exc))

    return GraphAgent(client, **kwargs)


def graph_available():
    """当前解释器能不能跑图引擎。"""
    try:
        import langgraph  # noqa: F401
        return True
    except ImportError:
        return False


GRAPH_PYTHON = r"D:\local\llm6\.venv\Scripts\python.exe"


def graph_hint():
    if graph_available():
        return ""
    exists = "（已安装）" if os.path.exists(GRAPH_PYTHON) else "（未安装）"
    return "图引擎需要 {0} {1}".format(GRAPH_PYTHON, exists)


def ensure_graph_runtime():
    """当前解释器跑不了图引擎时，自动用专用解释器重跑本脚本。

    这样在 VS Code 里直接点「运行」，或者 `python cli\\engine_compare.py`，
    都能工作——不需要手动复制一长串路径。
    """
    if graph_available():
        return

    import sys

    # 已经是专用解释器了还不可用 → 说明真没装，别再重跑
    if os.path.normcase(os.path.abspath(sys.executable)) == \
            os.path.normcase(os.path.abspath(GRAPH_PYTHON)):
        raise SystemExit("图引擎环境异常：{0} 里没有 langgraph，请重新安装".format(GRAPH_PYTHON))

    if not os.path.exists(GRAPH_PYTHON):
        # 专用环境还没建：给出可执行的命令，不抛栈
        raise SystemExit(
            "图引擎不可用：当前 Python {0} 没有 langgraph，且 {1} 不存在。\n"
            "先建环境：\n"
            "  uv python install 3.12\n"
            "  uv venv --python 3.12 D:\\local\\llm6\\.venv\n"
            "  uv pip install --python D:\\local\\llm6\\.venv\\Scripts\\python.exe "
            "langgraph httpx".format(
                ".".join(map(str, __import__("sys").version_info[:3])), GRAPH_PYTHON))

    import subprocess

    sys.stdout.flush()
    print("（当前解释器没有 langgraph，自动切到图引擎环境）")
    print("  " + GRAPH_PYTHON)
    sys.stdout.flush()
    code = subprocess.call([GRAPH_PYTHON, sys.argv[0]] + sys.argv[1:])
    raise SystemExit(code)
