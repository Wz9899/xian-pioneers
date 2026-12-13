# -*- coding: utf-8 -*-
"""rag_ask.py — 「提问 → 检索 → 带引用回答」的公共流程。

被两个入口复用：
    cli/rag.py          作业演示：独立的 RAG 问答
    cli/checklist.py    个人 agent：--ask-docs 时走这里

所以它放在 src/，不算「作业专属」，也不算「个人 agent 专属」。
"""
import re

import kb_index
import kb_retriever
import prompts
import tools_rag

CITE_RE = re.compile(r"\[(\d+)\]")
SOURCE_RE = re.compile(r"\[(\d+)\] 来源：([^\n（]+)")


def ask(question, index, client, k=5, rerank=True, expand=True, threshold=None,
        engine="legacy"):
    """返回 (answer, sources, refused)。

    refused=True 时不会调用模型——预检索的覆盖率已经判死。
    engine="graph" 时，整个问答跑在 LangGraph 上（检索变成 tools 节点）。
    """
    rough = kb_retriever.search(index, question, k=k, use_rerank=False)
    if kb_retriever.should_refuse(rough, threshold):
        return "", {}, True

    tools_rag.configure(client=client if rerank else None, rerank=rerank,
                        expand=expand and rerank, neighbors=True)

    import engine as engine_mod
    agent = engine_mod.create_agent(client, engine=engine, profile="rag",
                                    max_steps=4, live=False)
    agent.messages[0]["content"] += "\n\n" + prompts.RAG_HINT

    answer = agent.run(question)

    sources = {}
    for kind, text in agent.trace:
        if kind != "result":
            continue
        for match in SOURCE_RE.finditer(text):
            sources[int(match.group(1))] = match.group(2).strip()

    cited = sorted(set(int(value) for value in CITE_RE.findall(answer)))
    return answer, {n: sources.get(n, "(未找到来源)") for n in cited}, False
