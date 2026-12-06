# -*- coding: utf-8 -*-
"""tools_rag.py — 把检索包装成 agent 能调用的工具。

两个工具：
    search_docs  检索知识库，返回带 [1][2] 编号的上下文
    list_docs    看看知识库里有哪些文档

精排可选：`configure(client, rerank=True)` 之后会多一次 LLM 调用。
"""
import kb_index
import kb_retriever
from tools import tool

_STATE = {"client": None, "rerank": False, "expand": False,
          "neighbors": False, "index": None}


def configure(client=None, rerank=False, expand=False, neighbors=False):
    _STATE["client"] = client
    _STATE["rerank"] = rerank
    _STATE["expand"] = expand
    _STATE["neighbors"] = neighbors
    _STATE["index"] = None            # 强制重新加载


def _index():
    if _STATE["index"] is None:
        _STATE["index"] = kb_index.load_index()
    return _STATE["index"]


@tool(
    name="search_docs",
    description=(
        "检索团队知识库（项目文档、周报、说明书、Prompt 笔记）。"
        "回答任何关于本项目/规范/流程的问题之前，必须先调用本工具，"
        "不要凭记忆回答。返回内容带 [1][2] 编号，引用时使用这些编号。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "检索关键词或短句"},
            "k": {"type": "integer", "description": "返回几条，默认 5"},
        },
        "required": ["query"],
    },
)
def search_docs(query, k=5):
    query = (query or "").strip()
    if not query:
        return "错误：检索词不能为空。"

    try:
        k = max(1, min(int(k or 5), 8))
    except (TypeError, ValueError):
        k = 5

    try:
        index = _index()
    except RuntimeError as exc:
        return "错误：{0}".format(exc)

    hits = kb_retriever.search(
        index, query, k=k, client=_STATE["client"], use_rerank=_STATE["rerank"]) \
        if not _STATE["expand"] else kb_retriever.search_multi(
            index, query, client=_STATE["client"], k=k,
            use_rerank=_STATE["rerank"])

    if _STATE["neighbors"]:
        hits = kb_retriever.expand_neighbors(index, hits, extra=2)

    if not hits or kb_retriever.should_refuse(hits):
        coverage = kb_retriever.best_coverage(hits)
        return ("资料不足：知识库里没有找到与「{0}」相关的内容（最高覆盖率 {1:.2f}）。"
                "请不要编造，直接说明找不到。").format(query, coverage)

    header = "检索到 {0} 条资料（引用时用编号）：".format(len(hits))
    return header + "\n\n" + kb_retriever.format_context(hits)


@tool(
    name="list_docs",
    description="列出知识库里已索引的文档，用于说明「我能回答哪些范围的问题」。",
    parameters={"type": "object", "properties": {}, "required": []},
)
def list_docs():
    try:
        index = _index()
    except RuntimeError as exc:
        return "错误：{0}".format(exc)

    lines = ["知识库共 {0} 个文档、{1} 个片段（索引于 {2}）：".format(
        len(index["docs"]), index["n_chunks"], index["built_at"])]
    for doc in index["docs"]:
        lines.append("  - {0}（{1} 块）".format(doc["path"], len(doc["chunks"])))
    return "\n".join(lines)


if __name__ == "__main__":
    print(list_docs())
    print()
    print(search_docs("飞书加签怎么算", 3)[:600])
