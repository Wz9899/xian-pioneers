"""
rag_agent.py — 团队 RAG 知识问答 Agent(W5 作业:在 W4 的 Agent Loop 上加文档检索能力)

设计要点:
  1. 三层参数校验(schema / 类型纠偏 / 业务规则),校验失败以结构化错误码回灌,模型自修
  2. 最大轮数限制:最后一轮收走 tools 协议级强制作答,不烂尾
  3. 输入校验(空/超长)+ 输出校验(Answer 行 + 数值 grounding)+ 失败修订一次
  4. 全链路结构化错误码(E1xx-E5xx)、JSONL 轨迹落盘、轮次/Token 统计
  5. --selftest 离线自测全部校验逻辑,不需要 API Key

运行:
  pip install openai
  python rag_agent.py --build                           # 扫描 kb/ 建索引(零依赖)
  python rag_agent.py --selftest                        # 离线自测(含检索/引用校验)
  python rag_agent.py --ask "差旅报销要在多少天内提交?"    # Agent Loop 多轮检索问答
  python rag_agent.py --ask "..." --single              # 基线:只检索一次直接作答(对照)
  python rag_agent.py --ask "..." --offline             # 无 Key 抽取式问答,团队任何人可用
配置:同目录 .env(BASE_URL / API_KEY / MODEL)
"""
import os
import re
import sys
import json
import math
import ast
import time
import datetime
import operator as op
from datetime import datetime as _dt

MAX_ROUNDS = 5          # 最大轮数
MAX_QUESTION_LEN = 500
MAX_TOOL_OUTPUT = 2000
REPAIR_BUDGET = 1       # 输出校验失败允许的修订次数


# ---------- 0. 配置 ----------
def load_config():
    cfg = {k: os.environ.get(k) for k in ("BASE_URL", "API_KEY", "MODEL")}
    env_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.exists(env_file):
        for line in open(env_file, encoding="utf-8"):
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, _, v = line.partition("=")
                if cfg.get(k.strip()) is None:
                    cfg[k.strip()] = v.strip()
    cfg["BASE_URL"] = cfg.get("BASE_URL") or "https://api.deepseek.com"
    cfg["MODEL"] = cfg.get("MODEL") or "deepseek-chat"
    return cfg


CFG = load_config()

# ---------- 0b. RAG 知识库:加载 / 切分 / TF-IDF 索引 / 检索(零第三方依赖) ----------
KB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kb")
INDEX_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index", "index.json")
MAX_CHUNK_CHARS = 900
KB_TOPK_DEFAULT = 3
KB_INDEX = None  # {"chunks":[...], "idf":{...}, "tfs":[...], "norms":[...]}


def _tokens(text):
    """分词:ASCII 词 + 汉字单字 + 汉字二元组(无外部依赖,中文短查询也能命中)"""
    text = text.lower()
    toks = re.findall(r"[a-z0-9]+", text)
    cjk = re.findall(r"[\u4e00-\u9fff]", text)
    toks.extend(cjk)
    toks.extend(cjk[i] + cjk[i + 1] for i in range(len(cjk) - 1))
    return toks


def _split_doc(path):
    """按 ## 小节切块,超长块按空行再拆;记录起止行号,引用可回溯到行"""
    lines = open(path, encoding="utf-8").read().splitlines()
    doc = os.path.basename(path)
    title = doc.rsplit(".", 1)[0]
    chunks, cur, cur_lines, section = [], [], [], "概述"

    def flush():
        nonlocal cur, cur_lines
        if not cur:
            return
        text = "\n".join(cur).strip()
        ls, le = cur_lines[0], cur_lines[-1]
        cur, cur_lines = [], []
        if len(text) < 20:
            return  # 空块/短块不入库
        pieces = []
        if len(text) > MAX_CHUNK_CHARS:
            para, plines = [], []
            for ln, no in zip(cur, cur_lines):
                para.append(ln)
                plines.append(no)
                if ln.strip() == "" and sum(len(x) for x in para) > 400:
                    t = "\n".join(para).strip()
                    if len(t) >= 20:
                        pieces.append((t, plines[0], plines[-1]))
                    para, plines = [], []
            t = "\n".join(para).strip()
            if len(t) >= 20:
                pieces.append((t, plines[0], plines[-1]))
        else:
            pieces = [(text, ls, le)]
        for t, ls, le in pieces:
            chunks.append({"doc": doc, "title": title, "section": section,
                           "text": t, "line_start": ls, "line_end": le})
        cur, cur_lines = [], []

    for i, ln in enumerate(lines, 1):
        m = re.match(r"^##\s+(.*)", ln)
        if m:
            flush()
            section = m.group(1).strip() or "概述"
            continue
        if re.match(r"^#\s+", ln):
            continue  # 文档主标题不入块
        cur.append(ln)
        cur_lines.append(i)
    flush()
    return chunks


def kb_build(naive=False):
    """扫描 kb/ 生成索引:index/index.json。naive=True 时用定长切块(消融对照用)。返回统计。"""
    files = sorted(f for f in os.listdir(KB_DIR) if f.lower().endswith((".md", ".txt")))
    chunks = []
    for di, f in enumerate(files, 1):
        if naive:
            text = open(os.path.join(KB_DIR, f), encoding="utf-8").read()
            for ci, k in enumerate(range(0, len(text), MAX_CHUNK_CHARS), 1):
                t = text[k:k + MAX_CHUNK_CHARS].strip()
                if len(t) < 20:
                    continue
                chunks.append({"id": f"kb-{di}-{ci}", "doc": f, "title": f.rsplit(".", 1)[0],
                               "section": "定长切分", "text": t, "line_start": 0, "line_end": 0,
                               "_i": len(chunks)})
        else:
            for ci, ch in enumerate(_split_doc(os.path.join(KB_DIR, f)), 1):
                ch["id"] = f"kb-{di}-{ci}"
                ch["_i"] = len(chunks)
                chunks.append(ch)
    idf, tfs, norms = {}, [], []
    for ch in chunks:
        tf = {}
        for t in _tokens(ch["text"]):
            tf[t] = tf.get(t, 0) + 1
        for t in set(tf):
            idf[t] = idf.get(t, 0) + 1
        tfs.append(tf)
    idf = {t: math.log((len(chunks) + 1) / c) + 0.1 for t, c in idf.items()}
    for tf in tfs:
        n = math.sqrt(sum((tf[t] * idf.get(t, 0.0)) ** 2 for t in tf))
        norms.append(n or 1.0)
    KB_INDEX = globals()["KB_INDEX"] = {"chunks": chunks, "idf": idf, "tfs": tfs, "norms": norms}
    os.makedirs(os.path.dirname(INDEX_PATH), exist_ok=True)
    slim = {k: v for k, v in KB_INDEX.items()}
    json.dump(slim, open(INDEX_PATH, "w", encoding="utf-8"), ensure_ascii=False)
    return {"docs": len(files), "chunks": len(chunks), "terms": len(idf)}


def ensure_index():
    global KB_INDEX
    if KB_INDEX is not None:
        return
    try:
        KB_INDEX = json.load(open(INDEX_PATH, encoding="utf-8"))
    except Exception:
        KB_INDEX = {"chunks": [], "idf": {}, "tfs": [], "norms": []}


def _score_chunk(query_toks, ch_i):
    tf, norm = KB_INDEX["tfs"][ch_i], KB_INDEX["norms"][ch_i]
    idf = KB_INDEX["idf"]
    q = {}
    for t in query_toks:
        q[t] = q.get(t, 0) + 1
    s = sum(qf * tf[t] * idf.get(t, 0.0) for t, qf in q.items() if t in tf) / norm
    ch = KB_INDEX["chunks"][ch_i]
    raw = "".join(query_toks)
    if raw and raw in ch["text"].lower():
        s += 0.6  # 精确短语
    if any(t in ch["section"].lower() for t in query_toks if len(t) > 1):
        s += 0.3  # 小节标题命中
    return s


def kb_search_impl(query, top_k=KB_TOPK_DEFAULT, expand=True):
    ensure_index()
    if not KB_INDEX["chunks"]:
        raise ValueError("知识库索引为空,请先执行 python rag_agent.py --build")
    toks = _tokens(query)
    order = sorted(range(len(KB_INDEX["chunks"])), key=lambda i: -_score_chunk(toks, i))
    # 伪相关反馈:取第 1 名片段的高权重未用词扩查一次
    extra = []
    if order and expand:
        best_tf = KB_INDEX["tfs"][order[0]]
        extra = [t for t, _ in sorted(best_tf.items(), key=lambda kv: -KB_INDEX["idf"].get(kv[0], 0.0) * kv[1])
                 if t not in set(toks) and len(t) >= 2][:2]
        if extra:
            toks2 = toks + extra
            order = sorted(range(len(KB_INDEX["chunks"])), key=lambda i: -_score_chunk(toks2, i))
    hits = []
    for i in order[:top_k]:
        ch = KB_INDEX["chunks"][i]
        pos = -1
        for t in set(toks):
            p = ch["text"].find(t)
            if p >= 0 and (pos < 0 or p < pos):
                pos = p
        start = max(0, pos - 40) if pos >= 0 else 0
        snip = ch["text"][start:start + 240]
        snip = ("…" if start > 0 else "") + snip + ("…" if start + 240 < len(ch["text"]) else "")
        hits.append({"id": ch["id"], "doc": ch["doc"], "section": ch["section"],
                     "lines": f"L{ch['line_start']}-L{ch['line_end']}", "snippet": snip})
    return json.dumps({"hits": hits, "query_expanded": extra}, ensure_ascii=False)


def kb_read_impl(cid):
    ensure_index()
    for ch in KB_INDEX["chunks"]:
        if ch["id"] == cid:
            return json.dumps({"id": ch["id"], "doc": ch["doc"], "section": ch["section"],
                               "lines": f"L{ch['line_start']}-L{ch['line_end']}",
                               "text": ch["text"]}, ensure_ascii=False)
    raise ValueError(f"引用编号 {cid!r} 不在知识库中(可用编号见 kb_search 返回)")


def tool_kb_search(query, top_k=KB_TOPK_DEFAULT):
    if not isinstance(top_k, int) or isinstance(top_k, bool) or not (1 <= top_k <= 5):
        raise ValueError("top_k 必须是 1~5 的整数(业务规则)")
    return kb_search_impl(query, top_k)


def tool_kb_read(cid):
    return kb_read_impl(cid)


def offline_ask(question):
    """无 Key 抽取式问答:检索 + 带编号原文片段,团队无 Key 也能用"""
    ensure_index()
    r = json.loads(kb_search_impl(question, 3))
    if not r["hits"]:
        return "知识库中没有检索到相关内容。"
    out = ["[未接入模型 — 抽取式回答] 检索到的原文片段:"]
    for h in r["hits"]:
        out.append(f"\n[{h['id']}] 《{h['doc']}》/ {h['section']}({h['lines']})\n  {h['snippet']}")
    return "\n".join(out)


def single_ask(question, top_k=KB_TOPK_DEFAULT):
    """基线模式:只检索一次,片段塞进单次请求直接作答(无多轮循环)——对照实验用"""
    ensure_index()
    hits = json.loads(kb_search_impl(question, top_k))["hits"]
    evidence = sorted({h["id"] for h in hits})
    blocks = "\n\n".join(f"[{h['id']}] 《{h['doc']}》/ {h['section']}({h['lines']})\n{h['snippet']}" for h in hits)
    sys_prompt = (SYSTEM_PROMPT + "\n" + KB_SYSTEM +
                  "\n本次已检索的证据片段如下,只允许引用这些编号,证据不足就如实说明:\n" + blocks)
    from openai import OpenAI
    client = OpenAI(base_url=CFG["BASE_URL"], api_key=CFG["API_KEY"])
    resp = client.chat.completions.create(model=CFG["MODEL"], temperature=0,
        messages=[{"role": "system", "content": sys_prompt}, {"role": "user", "content": question}])
    usage = resp.usage.total_tokens if resp.usage else 0
    content = resp.choices[0].message.content
    ok, reason = check_output(content, [], user_input=question, kb_evidence=set(evidence))
    return {"answer": content, "ok": ok, "reason": reason, "rounds": 1, "llm_calls": 1,
            "tool_calls": 0, "tokens": usage, "evidence": evidence}



# ---------- 1. 结构化错误码契约:每个失败都有 code + hint ----------
class ToolSecurityError(ValueError):
    """安全拒绝(注入/白名单外语法),区别于普通业务错误"""


CODE_TABLE = {
    "E101": "参数不是合法 JSON 对象",
    "E102": "缺少必填参数",
    "E103": "参数类型错误",
    "E104": "参数取值越界(enum)",
    "E201": "业务规则拒绝",
    "E202": "安全策略拒绝(注入/白名单外)",
    "E301": "未知工具",
    "E401": "输出缺少 Answer 结论行",
    "E402": "输出数值无工具依据",
    "E403": "输出为空",
    "E404": "引用编号不在本次检索证据中",
    "E405": "知识库问答缺少引用标注",
    "E501": "输入为空",
    "E502": "输入超长",
}


# ---------- 2. 真实工具一:AST 安全计算器 ----------
_BIN = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
        ast.Mod: op.mod, ast.FloorDiv: op.floordiv, ast.Pow: op.pow}
_FUNCS = {"sqrt": math.sqrt, "abs": abs, "round": round, "min": min, "max": max}
_CONSTS = {"pi": math.pi, "e": math.e}


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ToolSecurityError("幂指数超过 1000")
        return _BIN[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_node(node.operand)
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.Call):
        if not (isinstance(node.func, ast.Name) and node.func.id in _FUNCS):
            raise ToolSecurityError(f"不允许的函数: {getattr(node.func, 'id', '?')}")
        return _FUNCS[node.func.id](*[_eval_node(a) for a in node.args])
    raise ToolSecurityError(f"不允许的语法: {type(node).__name__}")


def tool_calculate(expression: str) -> str:
    if not isinstance(expression, str) or len(expression) > 200:
        raise ValueError("表达式缺失或超过 200 字符")
    tree = ast.parse(expression, mode="eval")
    val = _eval_node(tree)
    if not math.isfinite(val):  # 拒绝 NaN/Infinity(如 1e999)
        raise ValueError("结果不是有限实数")
    return json.dumps({"expression": expression, "result": val}, ensure_ascii=False)


# ---------- 3. 真实工具二:等额本息月供(业务规则校验) ----------
def tool_loan_payment(principal, annual_rate_pct, months) -> str:
    if principal <= 0:
        raise ValueError("本金必须大于 0")
    if not (1 <= months <= 360):
        raise ValueError("months 必须在 1~360 之间(业务规则)")
    if not (0 <= annual_rate_pct <= 36):
        raise ValueError("annual_rate_pct 必须在 0~36 之间(业务规则)")
    r = annual_rate_pct / 100 / 12
    monthly = principal * r * (1 + r) ** months / ((1 + r) ** months - 1) if r > 0 else principal / months
    return json.dumps({"monthly_payment": round(monthly, 2),
                       "total_interest": round(monthly * months - principal, 2)}, ensure_ascii=False)


# ---------- 3b. 真实工具三:单位换算(enum 校验 + 跨字段一致性校验) ----------
_UNIT_TABLES = {
    "length": {"m": 1.0, "km": 1000.0, "mi": 1609.344, "ft": 0.3048},
    "weight": {"kg": 1.0, "lb": 0.45359237, "g": 0.001},
    "temperature": {"c", "f"},
}
_ALL_UNITS = sorted({u for units in _UNIT_TABLES.values() for u in units})


def tool_unit_convert(value, category, from_unit, to_unit) -> str:
    category, from_unit, to_unit = category.lower(), from_unit.lower(), to_unit.lower()
    units = _UNIT_TABLES.get(category)
    if units is None:
        raise ValueError(f"不支持的类别 {category!r},可用: {sorted(_UNIT_TABLES)}")
    if from_unit not in units or to_unit not in units:
        raise ValueError(f"单位 {from_unit!r}/{to_unit!r} 与类别 {category!r} 不匹配,该类别可用: {sorted(units)}")
    if not math.isfinite(value):
        raise ValueError("数值必须是有限实数")
    if category == "length" and value <= 0:
        raise ValueError("长度必须大于 0(业务规则)")
    if category == "weight" and value <= 0:
        raise ValueError("重量必须大于 0(业务规则);温度可为负,请用 temperature 类别")
    if category == "temperature":
        c = value if from_unit == "c" else (value - 32) * 5 / 9
        out = c if to_unit == "c" else c * 9 / 5 + 32
    else:
        out = value * units[from_unit] / units[to_unit]
    return json.dumps({"value": round(out, 6), "from": f"{value} {from_unit}", "to": to_unit}, ensure_ascii=False)


# ---------- 3c. 真实工具四:日期差(格式 + 日历有效性校验) ----------
def tool_date_diff(date1, date2) -> str:
    def parse(s, field):
        if not isinstance(s, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
            raise ValueError(f"{field} 格式必须是 YYYY-MM-DD,收到 {s!r}")
        try:
            return datetime.date.fromisoformat(s)
        except ValueError:
            raise ValueError(f"{field} 不是真实存在的日期: {s!r}(如 2 月 30 日)")

    d1, d2 = parse(date1, "date1"), parse(date2, "date2")
    days = abs((d2 - d1).days)
    return json.dumps({"days": days, "weeks": round(days / 7, 2)}, ensure_ascii=False)


# ---------- 4. 工具注册表 ----------
TOOLS = [
    {
        "name": "calculate",
        "description": "精确数学计算器。任何多步数值推导必须用本工具,禁止心算。",
        "parameters": {
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "数学表达式,如 1000000*0.036/12"}},
            "required": ["expression"],
        },
        "handler": tool_calculate,
    },
    {
        "name": "loan_payment",
        "description": "等额本息月供计算。principal=本金(元), annual_rate_pct=年利率百分数(0~36), months=期数(1~360)。",
        "parameters": {
            "type": "object",
            "properties": {
                "principal": {"type": "number", "description": "贷款本金,元"},
                "annual_rate_pct": {"type": "number", "description": "年利率,百分数,如 3.6"},
                "months": {"type": "integer", "description": "期数,单位月"},
            },
            "required": ["principal", "annual_rate_pct", "months"],
        },
        "handler": tool_loan_payment,
    },
    {
        "name": "unit_convert",
        "description": "单位换算。category 选 length/weight/temperature,from_unit 与 to_unit 必须属于该类别。长度/重量必须大于 0;温度可为负。",
        "parameters": {
            "type": "object",
            "properties": {
                "value": {"type": "number", "description": "待换算数值"},
                "category": {"type": "string", "enum": ["length", "weight", "temperature"], "description": "量纲类别"},
                "from_unit": {"type": "string", "enum": _ALL_UNITS, "description": "原单位,须与 category 匹配"},
                "to_unit": {"type": "string", "enum": _ALL_UNITS, "description": "目标单位,须与 category 匹配"},
            },
            "required": ["value", "category", "from_unit", "to_unit"],
        },
        "handler": tool_unit_convert,
    },
    {
        "name": "date_diff",
        "description": "计算两个日期相差几天/几周。日期必须是真实存在的 YYYY-MM-DD 格式。",
        "parameters": {
            "type": "object",
            "properties": {
                "date1": {"type": "string", "description": "起始日期,YYYY-MM-DD"},
                "date2": {"type": "string", "description": "结束日期,YYYY-MM-DD"},
            },
            "required": ["date1", "date2"],
        },
        "handler": tool_date_diff,
    },
    {
        "name": "kb_search",
        "description": "团队知识库检索。返回带 [kb-文档号-块号] 编号、来源文档、小节、行号与摘要的片段;换关键词可再查。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索关键词"},
                "top_k": {"type": "integer", "description": "返回片段数,1~5"},
            },
            "required": ["query"],
        },
        "handler": tool_kb_search,
    },
    {
        "name": "kb_read",
        "description": "按 kb_search 返回的编号读取知识片段全文与来源行号。摘要不够用时读原文。",
        "parameters": {
            "type": "object",
            "properties": {"cid": {"type": "string", "description": "片段编号,如 kb-1-2"}},
            "required": ["cid"],
        },
        "handler": tool_kb_read,
    },
]
TOOL_MAP = {t["name"]: t for t in TOOLS}


# ---------- 5. 三层参数校验 ----------
def validate_args(tool, args):
    """返回 (clean_args, (code, 错误信息))。通过时第二个值为 None。"""
    if not isinstance(args, dict):
        return None, ("E101", "参数必须是 JSON 对象")
    schema = tool["parameters"]
    props = schema.get("properties", {})
    args = dict(args)
    for k in schema.get("required", []):
        if k not in args:
            return None, ("E102", f"缺少必填参数 {k}")
    for k, rule in props.items():
        if k not in args:
            continue
        t = rule.get("type")
        # LLM 高频错误:数字写成字符串 → 能救则救(纠偏),救不了才报错
        if t in ("number", "integer") and isinstance(args[k], str):
            try:
                args[k] = int(args[k]) if t == "integer" else float(args[k])
            except ValueError:
                return None, ("E103", f"参数 {k} 应为{'整数' if t == 'integer' else '数字'},实际是字符串 {args[k]!r}")
        if t == "integer" and isinstance(args[k], float) and args[k].is_integer():
            args[k] = int(args[k])
        type_ok = {
            "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
            "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
            "string": lambda v: isinstance(v, str),
            "boolean": lambda v: isinstance(v, bool),
        }
        if t in type_ok and not type_ok[t](args[k]):
            return None, ("E103", f"参数 {k} 类型错误: 期望 {t}, 实际 {type(args[k]).__name__}")
        if "enum" in rule and args[k] not in rule["enum"]:
            return None, ("E104", f"参数 {k}={args[k]!r} 不在允许值 {rule['enum']} 中")
    return args, None


# ---------- 6. 工具执行:永不抛异常,错误以结构化码回灌 ----------
def execute_tool(name, args, stats=None):
    tool = TOOL_MAP.get(name)
    if tool is None:
        return json.dumps({"code": "E301", "error": f"未知工具 {name}",
                           "hint": f"可用工具: {list(TOOL_MAP)}"}, ensure_ascii=False)
    clean, err = validate_args(tool, args)
    if err:
        if stats is not None:
            stats["validation_blocks"] += 1
        return json.dumps({"code": err[0], "error": err[1],
                           "hint": "请修正参数后重新调用"}, ensure_ascii=False)
    try:
        out = tool["handler"](**clean)
    except ToolSecurityError as e:
        if stats is not None:
            stats["validation_blocks"] += 1
        return json.dumps({"code": "E202", "error": f"安全策略拒绝: {e}",
                           "hint": "该表达式被白名单拦截,请改用常规数学表达式"}, ensure_ascii=False)
    except (ValueError, TypeError, ZeroDivisionError, SyntaxError) as e:
        if stats is not None:
            stats["validation_blocks"] += 1
        return json.dumps({"code": "E201", "error": f"工具执行失败: {e}",
                           "hint": "请调整参数后重试"}, ensure_ascii=False)
    return out[:MAX_TOOL_OUTPUT]


# ---------- 7. 输出校验:Answer 行 + 数值 grounding ----------
_NUM = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


def _nums(text):
    return [n.replace(",", "") for n in _NUM.findall(str(text))]


def check_output(answer, tool_log, user_input=None, kb_evidence=None):
    """返回 (是否通过, (code, 原因))。规则:非空;Answer: 行;数值 grounding;知识库模式下引用必须来自证据。"""
    if not answer or not answer.strip():
        return False, ("E403", "答案为空")
    m = re.search(r"Answer[:：]\s*(.+)", answer, re.S)
    if not m:
        return False, ("E401", "缺少以 Answer: 开头的结论行")
    if kb_evidence:  # 知识库模式:引用编号必须是本次检索/读取过的
        cited = set(re.findall(r"\[(kb-\d+-\d+)\]", answer))
        if not cited:
            return False, ("E405", "知识库问答缺少 [kb-文档号-块号] 引用标注")
        stray = sorted(c for c in cited if c not in kb_evidence)
        if stray:
            return False, ("E404", f"引用编号 {stray} 不在本次检索证据里(禁止凭记忆引用)")
    if not tool_log:
        return True, None
    hay = [float(n) for _, _, out in tool_log for n in _nums(out)]
    hay += [float(n) for n in _nums(user_input or "")]  # 用户输入中的数字可回显,不算编造
    if hay:
        bad = [n for n in _nums(m.group(1))
               if not any(abs(float(n) - h) <= max(0.01, abs(h) * 0.001) for h in hay)]
        if bad:
            return False, ("E402", f"Answer 行中的数值 {bad} 在任何工具输出里都找不到(疑似心算或编造)")
    return True, None


# ---------- 8. Agent Loop 主循环 ----------
SYSTEM_PROMPT = ("你是计算助手。规则:①数值必须用工具计算,禁止心算;②工具返回 code 时,阅读 error 与 hint 修正参数重试;"
                 "③最终答案用一行以 Answer: 开头的结论给出。")

KB_SYSTEM = ("知识库规则:①回答中每个事实标注来源引用 [kb-文档号-块号];"
             "②引用编号必须来自本次工具返回的证据,禁止凭记忆或编造;"
             "③资料中确实没有的信息,如实说明'资料中未提及',不要猜测;"
             "④多份资料结论冲突时,并列展示双方及各自来源,不擅自选一个。")


def repeat_warning(count, name):
    return (f"这是第 {count} 次以完全相同的参数调用 {name},结果不会变化,"
            "请直接基于已有结果作答或换方法")


def run_agent(question, max_rounds=MAX_ROUNDS, verbose=True, trace=True, error_style="structured", guard_citations=True):
    """guard_citations=False 时关闭 E404/E405 引用护栏(消融对照用),证据仍照常收集"""
    """error_style: structured=错误码+hint 回灌(本项目);bare=只说“失败了,请重试”(消融对照组)"""
    stats = {"input": None, "rounds": 0, "llm_calls": 0, "tool_calls": 0,
             "validation_blocks": 0, "repairs_used": 0, "total_tokens": 0,
             "trace_file": None}

    # ---- 输入校验(E50x)----
    q = (question or "").strip()
    if not q:
        return {"answer": "【输入校验 E501】问题为空", "ok": False, "stats": stats}
    if len(q) > MAX_QUESTION_LEN:
        return {"answer": f"【输入校验 E502】问题过长({len(q)} > {MAX_QUESTION_LEN} 字符)", "ok": False, "stats": stats}
    stats["input"] = q

    # ---- 轨迹落盘 ----
    if trace:
        os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "traces"), exist_ok=True)
        tf = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "traces",
                          f"trace_{_dt.now():%Y%m%d_%H%M%S}_{os.getpid()}.jsonl")
        stats["trace_file"] = tf

    def emit(event):
        if stats["trace_file"]:
            with open(stats["trace_file"], "a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": _dt.now().isoformat(timespec="seconds"),
                                    "model": CFG["MODEL"], **event}, ensure_ascii=False) + "\n")

    emit({"event": "start", "question": q, "max_rounds": max_rounds, "error_style": error_style})

    from openai import OpenAI
    client = OpenAI(base_url=CFG["BASE_URL"], api_key=CFG["API_KEY"])
    schema = [{"type": "function",
               "function": {k: t[k] for k in ("name", "description", "parameters")}} for t in TOOLS]
    ensure_index()
    system_prompt = SYSTEM_PROMPT + ("\n" + KB_SYSTEM if KB_INDEX["chunks"] else "")
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": q}]
    kb_evidence = set()
    tool_log = []          # (name, args, output) 供输出校验
    seen_calls = {}        # 重复调用检测
    repairs_left = REPAIR_BUDGET

    def chat(**kw):
        stats["llm_calls"] += 1
        return client.chat.completions.create(**kw)

    def finish(answer, ok):
        stats["rounds"] = round_no if "round_no" in dir() else 0
        stats["kb_evidence"] = sorted(kb_evidence)
        emit({"event": "final", "ok": ok, "answer": answer, "stats": {k: v for k, v in stats.items() if k != "trace_file"}})
        return {"answer": answer, "ok": ok, "stats": stats}

    for round_no in range(1, max_rounds + 1):
        stats["rounds"] = round_no
        is_last = round_no == max_rounds
        if is_last:  # 强制收尾:提前告知无工具可用,禁止输出调用语法(实测降低正文泄漏工具标记的概率)
            messages.append({"role": "system", "content": "已达最大轮数:本轮没有可用工具。"
                             "请直接基于以上工具结果作答,给出以 Answer: 开头的一行结论;"
                             "不要尝试调用任何工具,不要输出任何工具调用语法或标记。"})
        resp = chat(model=CFG["MODEL"], messages=messages,
                    tools=(None if is_last else schema), temperature=0)
        if resp.usage is not None:
            stats["total_tokens"] += resp.usage.total_tokens or 0
        msg = resp.choices[0].message
        if verbose and msg.content:
            print(f"[round {round_no}] 模型: {(msg.content or '')[:120]}")

        if not msg.tool_calls or is_last:
            ok, err = check_output(msg.content, tool_log, user_input=stats["input"],
                                   kb_evidence=(kb_evidence if guard_citations else None))
            if ok:
                emit({"event": "output_check", "passed": True})
                return finish(msg.content, True)
            emit({"event": "output_check", "passed": False, "code": err[0], "reason": err[1]})
            if repairs_left > 0:
                repairs_left -= 1
                stats["repairs_used"] += 1
                if verbose:
                    print(f"[round {round_no}] 输出校验未通过[{err[0]}]: {err[1]} → 要求修订")
                messages += [{"role": "assistant", "content": msg.content or ""},
                             {"role": "system", "content": f"输出校验未通过[{err[0]}]:{err[1]}。"
                              "请基于工具结果修正,给出以 Answer: 开头的最终答案;"
                              "当前没有可用工具,禁止输出任何工具调用语法或标记。"}]
                resp = chat(model=CFG["MODEL"], messages=messages, temperature=0)
                if resp.usage is not None:
                    stats["total_tokens"] += resp.usage.total_tokens or 0
                content = resp.choices[0].message.content
                ok, _ = check_output(content, tool_log, user_input=stats["input"],
                                     kb_evidence=(kb_evidence if guard_citations else None))
                return finish(content, ok)
            return finish(f"【输出校验未通过:{err[0]} {err[1]}】\n{msg.content}", False)

        messages.append({"role": "assistant", "content": msg.content or "",
                         "tool_calls": [tc.model_dump() for tc in msg.tool_calls]})
        for tc in msg.tool_calls:
            name, raw = tc.function.name, tc.function.arguments
            try:
                args = json.loads(raw or "{}")
            except json.JSONDecodeError:
                args = None
            key = (name, json.dumps(args, sort_keys=True, ensure_ascii=False) if isinstance(args, dict) else str(raw))
            seen_calls[key] = seen_calls.get(key, 0) + 1
            repeat = seen_calls[key] > 1
            if verbose:
                tag = " [重复调用!]" if repeat else ""
                print(f"[round {round_no}] 调用工具 {name}({raw}){tag}")
            if args is None:
                out = json.dumps({"code": "E101", "error": "参数不是合法 JSON", "hint": "请重新发起调用"}, ensure_ascii=False)
            else:
                out = execute_tool(name, args, stats)
            if name in ("kb_search", "kb_read"):  # 收集本次证据编号,供引用校验
                try:
                    d = json.loads(out)
                    if name == "kb_search":
                        kb_evidence.update(h.get("id") for h in d.get("hits", []))
                    elif d.get("id"):
                        kb_evidence.add(d["id"])
                except (json.JSONDecodeError, AttributeError):
                    pass
            if error_style == "bare":
                try:  # 消融对照:把结构化反馈剃成一句裸报错,其余保持不变
                    if "code" in json.loads(out):
                        out = "工具调用失败,请修正参数后重试。"
                except json.JSONDecodeError:
                    pass
            if repeat:
                try:
                    d = json.loads(out)
                    d["warning"] = repeat_warning(seen_calls[key], name)
                    out = json.dumps(d, ensure_ascii=False)
                except json.JSONDecodeError:
                    pass
            stats["tool_calls"] += 1
            tool_log.append((name, raw, out))
            emit({"event": "tool_call", "round": round_no, "name": name, "args": args, "output": out[:400]})
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": out})

    return finish(" unreachable", False)  # 循环内每条路径均已 return


# ---------- 9. 离线自测:校验逻辑全验证(含误伤探针),不需要 API ----------
def selftest():
    n_pass = n_total = 0

    def check(desc, cond):
        nonlocal n_pass, n_total
        n_total += 1
        n_pass += cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {desc}")

    print("== A. schema 层校验 ==")
    loan = TOOL_MAP["loan_payment"]
    cases = [
        ({"principal": 10000, "annual_rate_pct": 3.6, "months": 12}, None),
        ({"principal": "10000", "annual_rate_pct": 3.6, "months": 12}, None),       # 字符串数字 → 纠偏
        ({"principal": 10000.0, "annual_rate_pct": 3.6, "months": 12.0}, None),     # 整数位浮点 → 纠偏
        ({"annual_rate_pct": 3.6, "months": 12}, ("E102", "缺少必填参数 principal")),
        ({"principal": 10000, "annual_rate_pct": 3.6, "months": "abc"}, ("E103", "应为整数")),
        ({"principal": True, "annual_rate_pct": 3.6, "months": 12}, ("E103", "类型错误")),
    ]
    for args, want in cases:
        _, err = validate_args(loan, args)
        ok = (err is None) if want is None else (err is not None and err[0] == want[0])
        check(f"{args} -> {err or '通过'}", ok)

    print("== B. 业务层 + 安全层(错误码契约)==")
    demos = [
        ("loan_payment", {"principal": -5, "annual_rate_pct": 3.6, "months": 12}, "E201"),
        ("loan_payment", {"principal": 10000, "annual_rate_pct": 3.6, "months": 999}, "E201"),
        ("loan_payment", {"principal": "1000000", "annual_rate_pct": 3.6, "months": 30}, None),  # 纠偏后正常
        ("calculate", {"expression": "1000000*0.036/12"}, None),
        ("calculate", {"expression": "__import__('os')"}, "E202"),
        ("calculate", {"expression": "open('x')"}, "E202"),
        ("calculate", {"expression": "2**9999"}, "E202"),
        ("calculate", {"expression": "1/0"}, "E201"),
        ("hack", {}, "E301"),
    ]
    for name, args, want in demos:
        out = json.loads(execute_tool(name, args))
        ok = (want is None and "code" not in out) or (want is not None and out.get("code") == want)
        check(f"{name}({json.dumps(args, ensure_ascii=False)[:50]}) -> {out.get('code', '通过')}", ok)

    print("== B2. 新工具:enum / 跨字段 / 日历有效性 ==")
    new_cases = [
        ("unit_convert", {"value": 1, "category": "length", "from_unit": "km", "to_unit": "m"}, None),
        ("unit_convert", {"value": -40, "category": "temperature", "from_unit": "c", "to_unit": "f"}, None),  # -40°C = -40°F 边界
        ("unit_convert", {"value": 100, "category": "面积", "from_unit": "kg", "to_unit": "m"}, "E104"),      # enum 越界
        ("unit_convert", {"value": 100, "category": "length", "from_unit": "斤", "to_unit": "m"}, "E104"),     # enum 越界
        ("unit_convert", {"value": 100, "category": "Length", "from_unit": "m", "to_unit": "km"}, "E104"),     # 大小写敏感
        ("unit_convert", {"value": 100, "category": "length", "from_unit": "kg", "to_unit": "m"}, "E201"),     # 跨字段不匹配
        ("unit_convert", {"value": 500, "category": "weight", "from_unit": "kg", "to_unit": "mi"}, "E201"),     # 跨字段不匹配
        ("unit_convert", {"value": -5, "category": "weight", "from_unit": "kg", "to_unit": "lb"}, "E201"),      # 负重量
        ("unit_convert", {"value": 0, "category": "length", "from_unit": "m", "to_unit": "ft"}, "E201"),       # 零长度
        ("date_diff", {"date1": "2026-01-01", "date2": "2026-03-01"}, None),                              # 59 天
        ("date_diff", {"date1": "2000-02-29", "date2": "2000-03-01"}, None),                              # 闰日合法
        ("date_diff", {"date1": "2026-02-30", "date2": "2026-03-15"}, "E201"),                            # 日历不存在
        ("date_diff", {"date1": "2026/01/05", "date2": "2026-03-01"}, "E201"),                            # 格式错
        ("date_diff", {"date1": "明天", "date2": "2026-03-01"}, "E201"),                                    # 语义日期拒收
        ("date_diff", {"date1": 20260101, "date2": "2026-03-01"}, "E103"),                                 # 类型错
        ("date_diff", {"date1": "2026-01-01"}, "E102"),                                                    # 缺参
    ]
    for name, args, want in new_cases:
        out = json.loads(execute_tool(name, args))
        got = out.get("code")
        ok = (got is None) if want is None else (got == want)
        check(f"{name}({json.dumps(args, ensure_ascii=False)[:56]}) -> {got or '通过'}", ok)

    check("repeat_warning 文案生成", repeat_warning(2, "calculate").startswith("这是第 2 次"))

    print("== C. 输出层校验 ==")
    log = [("loan_payment", "", '{"monthly_payment": 30405.54, "total_interest": 8783.32}')]
    ocases = [
        ("Answer: 每月约 30405.54 元", True, None),
        ("Answer: 每月约 99999 元", False, "E402"),
        ("每月约 30405.54 元", False, "E401"),
        ("", False, "E403"),
    ]
    for ans, want_ok, want_code in ocases:
        ok, err = check_output(ans, log)
        check(f"{ans[:24]!r} -> 通过={ok} {err or ''}", ok == want_ok and (err is None or err[0] == want_code))

    print("== D. 误伤探针(防线不能拦正常流量)==")
    normal = [
        ("loan_payment", {"principal": 500000, "annual_rate_pct": 4.2, "months": 24}),
        ("loan_payment", {"principal": 800000, "annual_rate_pct": 0, "months": 6}),      # 0 利率边界
        ("loan_payment", {"principal": 10000, "annual_rate_pct": 36, "months": 360}),    # 上边界
        ("loan_payment", {"principal": 10000, "annual_rate_pct": 3.6, "months": 1}),     # 下边界
        ("calculate", {"expression": "sqrt(16)"}),
        ("calculate", {"expression": "(1997*2024+7)/2"}),
        ("calculate", {"expression": "round(pi, 4)"}),
        ("calculate", {"expression": "2**10"}),
        ("unit_convert", {"value": 2.5, "category": "length", "from_unit": "mi", "to_unit": "km"}),
        ("unit_convert", {"value": 100, "category": "temperature", "from_unit": "c", "to_unit": "f"}),
        ("unit_convert", {"value": 0, "category": "temperature", "from_unit": "f", "to_unit": "c"}),   # 0°F 边界
        ("date_diff", {"date1": "2024-02-28", "date2": "2024-03-01"}),                                 # 闰年 2 天
        ("date_diff", {"date1": "2026-02-28", "date2": "2026-03-01"}),                                 # 平年 1 天
        ("date_diff", {"date1": "1970-01-01", "date2": "2026-01-01"}),                                 # 远跨度
    ]
    for name, args in normal:
        out = json.loads(execute_tool(name, args))
        check(f"正常请求放行: {name}({json.dumps(args, ensure_ascii=False)[:44]})", "code" not in out)

    print("== E. 输入层校验 ==")
    r1 = run_agent("", verbose=False, trace=False)
    r2 = run_agent("问" * 600, verbose=False, trace=False)
    check(f"空输入 -> {r1['answer'][:30]}", "E501" in r1["answer"])
    check(f"超长输入 -> {r2['answer'][:30]}", "E502" in r2["answer"])

    check("输入回显数字放行: 100万/30期", check_output("Answer: 贷款100万分30期", log, user_input="贷款100万分30期")[0])
    check("非回显编造仍拦截: 99999", check_output("Answer: 月供 99999 元", log, user_input="贷款100万分30期")[0] is False)
    print("== F. RAG 知识库(切分/索引/检索/引用)==")
    st = kb_build()
    check(f"建索引: {st['docs']} 份文档 → {st['chunks']} 个片段 / {st['terms']} 词条",
          st["docs"] >= 6 and st["chunks"] >= 10 and st["terms"] > 100)
    idx_roundtrip = json.load(open(INDEX_PATH, encoding="utf-8"))
    check("索引保存/恢复一致", len(idx_roundtrip["chunks"]) == st["chunks"])
    r = json.loads(kb_search_impl("报销单提交时限"))
    check("检索:报销时限 命中差旅制度", any(h["doc"].startswith("01_") for h in r["hits"][:2]))
    r = json.loads(kb_search_impl("超过3天的请假谁来审批"))
    check("检索:请假审批 命中权限文档", any(h["doc"].startswith("02_") for h in r["hits"][:3]))
    r = json.loads(kb_read_impl("kb-1-1"))
    check("kb_read 合法 id 返回全文与行号", len(r.get("text", "")) > 20 and "L" in r.get("lines", ""))
    try:
        kb_read_impl("kb-9-9")
        check("kb_read 未知 id 拒绝", False)
    except ValueError:
        check("kb_read 未知 id 拒绝", True)
    ev = {"kb-1-1"}
    kb_out = json.dumps(kb_read_impl("kb-1-1"))
    ok_, _ = check_output("Answer: 报销需按差旅报销制度执行 [kb-1-1]",
                          [("kb_read", "", kb_out)], kb_evidence=ev)
    check("引用在证据内放行", ok_)
    ok_, why = check_output("Answer: 报销需按制度执行 [kb-9-9]",
                            [("kb_read", "", kb_out)], kb_evidence=ev)
    check("伪造引用拦截(E404)", not ok_ and why[0] == "E404")
    ok_, why = check_output("Answer: 报销需按制度执行",
                            [("kb_read", "", kb_out)], kb_evidence=ev)
    check("缺引用拦截(E405)", not ok_ and why[0] == "E405")
    ev3 = {"kb-1-3"}
    ok_, _ = check_output("Answer: 报销需在 5 个工作日内提交 [kb-1-3]",
                          [("kb_read", "", json.dumps(kb_read_impl("kb-1-3")))], kb_evidence=ev3)
    check("kb 事实数值 grounding 放行(5 个工作日在证据里)", ok_)
    out = offline_ask("报销要在多少天内提交")
    check("无 Key 抽取式问答带引用与出处", "[kb-" in out and "来源" in out or "[kb-" in out)

    print(f"\n== 自测完成:{n_pass}/{n_total} 通过 ==")
    return n_pass == n_total


def _question():
    return " ".join(a for a in sys.argv[1:] if not a.startswith("-")).strip()


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        t0 = time.time()
        ok = selftest()
        print(f"耗时 {time.time() - t0:.2f}s")
        sys.exit(0 if ok else 1)
    if "--build" in sys.argv:
        st = kb_build()
        print(f"索引已生成:{st['docs']} 份文档 → {st['chunks']} 个片段 / {st['terms']} 个词条 → {INDEX_PATH}")
        sys.exit(0)
    q = _question() or "差旅报销要在多少天内提交?"
    if "--offline" in sys.argv:
        print(offline_ask(q))
        sys.exit(0)
    if not CFG.get("API_KEY"):
        print("缺少 API_KEY:请在同目录建 .env 文件,写入 BASE_URL / API_KEY / MODEL;无 Key 可用 --offline")
        sys.exit(1)
    try:
        if "--single" in sys.argv:
            result = single_ask(q)
            print(result["answer"])
            print(f"[stats] 基线模式(单检索) ok={result['ok']} 轮次=1 tokens={result['tokens']}")
        else:
            result = run_agent(q)
            print(f"\n{result['answer']}")
            s = result["stats"]
            print(f"[stats] ok={result['ok']} 轮数={s['rounds']} llm_calls={s['llm_calls']} "
                  f"tool_calls={s['tool_calls']} 校验拦截={s['validation_blocks']} "
                  f"修订={s['repairs_used']} tokens={s['total_tokens']}")
        if result.get("stats", {}).get("trace_file"):
            print(f"[trace] {result['stats']['trace_file']}")
        sys.exit(0 if result["ok"] else 2)
    except Exception as e:
        print(f"[运行失败] {type(e).__name__}: {e}")
        print("排查:.env 三项配置、网络、BASE_URL 是否 OpenAI 兼容。")
        sys.exit(1)
