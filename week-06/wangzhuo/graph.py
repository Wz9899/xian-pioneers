"""
graph.py — 手写 StateGraph 引擎(零第三方依赖)

把 W4-W5 的 for 循环重构为显式的节点 + 条件边。引擎只做三件事:
  1. 按边路由:从 entry 出发,每个节点执行后由固定边或条件边决定下一个节点;
  2. 状态传递:节点函数 fn(state) -> dict,返回的键合并进 state(浅合并,不改其他键);
  3. 防失控:总步数上限(图级保险丝,与业务层的 max_rounds 互补),超限抛 GraphLoopError。

设计约束(作业验收点):
  - 引擎不知道任何业务:没有 RAG、没有校验,只有节点/边/状态;
  - 每次执行记录节点轨迹 path,供"边覆盖"断言(每条边至少被一个用例走过);
  - 节点函数是纯 state 变换,可以脱离图单独单测。
"""
import json
import time
from datetime import datetime

END = "__end__"


class GraphLoopError(RuntimeError):
    """图级步数超限:业务层轮数上限失效时的最后保险丝"""


class StateGraph:
    def __init__(self, state_schema_hint=None):
        self._nodes = {}          # name -> fn(state) -> dict|None
        self._edges = {}          # name -> 固定后继
        self._conditional = {}    # name -> (router_fn, {key: node_name})
        self._entry = None

    def add_node(self, name, fn):
        if name == END:
            raise ValueError("节点名不能是 END")
        self._nodes[name] = fn
        return self

    def add_edge(self, a, b):
        if a in self._conditional:
            raise ValueError(f"{a} 已有条件边,不能再加固定边")
        self._edges[a] = b
        return self

    def add_conditional_edge(self, a, router, mapping):
        if a in self._edges:
            raise ValueError(f"{a} 已有固定边,不能再加条件边")
        unknown = [k for k in mapping.values() if k != END and k not in self._nodes]
        if unknown:
            raise ValueError(f"条件边指向未注册节点: {unknown}")
        self._conditional[a] = (router, mapping)
        return self

    def set_entry(self, name):
        self._entry = name
        return self

    def compile(self, max_steps=64):
        if self._entry is None:
            raise ValueError("未设置 entry")
        missing = [n for n in self._nodes if n != self._entry
                   and n not in self._edges and n not in self._conditional]
        if missing:
            raise ValueError(f"节点没有出边: {missing}")
        return CompiledGraph(self._nodes, self._edges, self._conditional, self._entry, max_steps)


class CompiledGraph:
    def __init__(self, nodes, edges, conditional, entry, max_steps):
        self._nodes, self._edges = nodes, edges
        self._cond, self._entry, self._max_steps = conditional, entry, max_steps

    def invoke(self, state):
        """从 entry 走到 END。返回 (final_state, trace);trace 记录节点轨迹与每步耗时。"""
        cur = dict(state or {})
        node = self._entry
        trace = []
        steps = 0
        while node != END:
            if steps >= self._max_steps:
                raise GraphLoopError(f"图执行超过 {self._max_steps} 步,path={trace}")
            t0 = time.time()
            fn = self._nodes[node]
            patch = fn(cur) or {}
            cur.update(patch)                      # 浅合并:节点只写自己关心的键
            dt = round(time.time() - t0, 4)
            trace.append({"node": node, "ms": dt})
            steps += 1
            node = self._next(node, cur)
        return cur, trace

    def _next(self, node, state):
        if node in self._edges:
            return self._edges[node]
        router, mapping = self._cond[node]
        key = router(state)
        if key not in mapping:
            raise ValueError(f"路由 {node} 返回未知分支 {key!r}, 可选: {list(mapping)}")
        return mapping[key]

    def dot(self):
        """导出 Graphviz DOT 文本,便于把图画出来(评委可直接渲染)。"""
        lines = ["digraph G {", '  rankdir=TB;']
        for n in self._nodes:
            lines.append(f'  "{n}" [shape=box];')
        lines.append(f'  "__start__" [shape=circle];')
        lines.append(f'  "__start__" -> "{self._entry}";')
        for a, b in self._edges.items():
            lines.append(f'  "{a}" -> "{b}";')
        for a, (router, mapping) in self._cond.items():
            for key, b in mapping.items():
                label = key.replace('"', "'")
                style = ' style=dashed' if b == END else ''
                lines.append(f'  "{a}" -> "{b if b != END else "__end__"}" [label="{label}"{style}];')
        lines.append('  "__end__" [shape=doublecircle];')
        lines.append("}")
        return "\n".join(lines)

    def mermaid(self):
        """导出 Mermaid 文本(可直接贴进 markdown 渲染)。"""
        out = ["graph TD"]
        out.append(f"  S((开始)) --> {self._entry}")
        for a, b in self._edges.items():
            out.append(f"  {a} --> {b}")
        for a, (router, mapping) in self._cond.items():
            for key, b in mapping.items():
                label = key.replace('"', "")
                if b == END:
                    out.append(f'  {a} -- "{label}" --> E((结束))')
                else:
                    out.append(f'  {a} -- "{label}" --> {b}')
        return "\n".join(out)
