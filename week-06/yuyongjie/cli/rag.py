# -*- coding: utf-8 -*-
"""rag.py — 作业入口：知识库问答（独立演示）。

    .\\.venv\\Scripts\\python.exe cli\\rag.py "MCP 握手分几步？"
    .\\.venv\\Scripts\\python.exe cli\\rag.py                     # 交互模式
    .\\.venv\\Scripts\\python.exe cli\\rag.py "..." --no-rerank   # 关掉精排做对比

流程见 src/rag_ask.py：
    1. BM25 预检索，覆盖率过低直接拒答（不花钱）；
    2. 否则交给 agent：调 search_docs 拿资料，按 [n] 编号作答；
    3. 把引用编号还原成「文件 › 章节」。

> 个人 agent 里的入口是 `cli\\checklist.py --ask-docs "..."`，两者共用同一段逻辑。
"""
import argparse
import os
import sys

import _bootstrap          # noqa: F401 — 把 src/ 加入 sys.path
import console_io
import kb_index
import llm
import rag_ask
from paths import PROJECT_ROOT


def main():
    console_io.setup()

    parser = argparse.ArgumentParser(description="知识库问答")
    parser.add_argument("question", nargs="?", help="问题；不填进入交互模式")
    parser.add_argument("--k", type=int, default=5, help="返回几条资料，默认 5")
    parser.add_argument("--no-rerank", action="store_true", help="关掉 LLM 精排")
    parser.add_argument("--no-expand", action="store_true", help="关掉多查询改写")
    parser.add_argument("--threshold", type=float, help="拒答阈值（覆盖率）")
    parser.add_argument("--model", help="覆盖模型")
    args = parser.parse_args()

    index = kb_index.load_index()

    print()
    print("═" * 72)
    print("  知识库问答　{0} 个文档 / {1} 个片段　索引于 {2}".format(
        len(index["docs"]), index["n_chunks"], index["built_at"]))
    print("═" * 72)

    stale = kb_index.stale_docs(index)
    if stale:
        print("  ⚠ 索引可能已过期（{0} 个文件改过，建议重跑 cli\\rag_index.py）：".format(len(stale)))
        for path in stale[:5]:
            print("      - " + path)

    client = llm.from_env(os.path.join(PROJECT_ROOT, ".env"), model=args.model)
    if not client.api_key:
        print("缺少 API Key：把 LLM_API_KEY 写进 .env")
        return 2

    try:
        if args.question:
            questions = [args.question]
        else:
            questions = []
            print("  输入问题，空行退出。")
            while True:
                try:
                    text = input("\n问 › ").strip()
                except EOFError:
                    break
                if not text:
                    break
                questions.append(text)

        for question in questions:
            print()
            print("─" * 72)
            print("  问：{0}".format(question))
            print("─" * 72)
            answer, sources, refused = rag_ask.ask(
                question, index, client, k=args.k,
                rerank=not args.no_rerank, expand=not args.no_expand,
                threshold=args.threshold)

            if refused:
                print("  文档里没有找到相关内容，无法回答。")
                print("  （可以换个说法，或先用 cli\\rag_index.py --stats 看看收录了哪些文档）")
                continue

            print(answer.strip() or "（空回答）")
            if sources:
                print()
                print("  引用来源：")
                for number, source in sorted(sources.items()):
                    print("    [{0}] {1}".format(number, source))
    finally:
        client.close()

    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
