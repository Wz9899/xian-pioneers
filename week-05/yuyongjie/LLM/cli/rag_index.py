# -*- coding: utf-8 -*-
"""rag_index.py — 建索引 / 增量更新 / 查看统计。

    .\\.venv\\Scripts\\python.exe cli\\rag_index.py            # 增量（默认）
    .\\.venv\\Scripts\\python.exe cli\\rag_index.py --rebuild  # 全量重建
    .\\.venv\\Scripts\\python.exe cli\\rag_index.py --stats    # 只看统计
"""
import argparse
import sys

import _bootstrap          # noqa: F401 — 把 src/ 加入 sys.path
import console_io
import kb_index


def main():
    console_io.setup()

    parser = argparse.ArgumentParser(description="知识库索引")
    parser.add_argument("--rebuild", action="store_true", help="全量重建")
    parser.add_argument("--stats", action="store_true", help="只显示现有索引统计")
    args = parser.parse_args()

    print()
    print("═" * 72)
    print("  知识库索引")
    print("═" * 72)

    if args.stats:
        index = kb_index.load_index()
        info = index["stats"]
        print("  构建时间：{0}".format(index["built_at"]))
        print("  文档 {0} 个 · 块 {1} 个 · 词元 {2} 种".format(
            info["files"], index["n_chunks"], info["terms"]))
        print()
        for doc in index["docs"]:
            print("    {0:<40} {1:>3} 块".format(doc["path"], len(doc["chunks"])))
        print()
        return 0

    kb_index.build(rebuild=args.rebuild)

    index = kb_index.load_index()
    print()
    print("  文档明细：")
    for doc in index["docs"]:
        print("    {0:<42} {1:>3} 块".format(doc["path"], len(doc["chunks"])))
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
