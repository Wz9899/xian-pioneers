# -*- coding: utf-8 -*-
"""kb_index.py — 建索引：切块 → 分词 → 统计 DF/IDF → 落盘。

零依赖的关键在分词：
- 英文/数字按标识符切（保留 `tenant_access_token` 这种词）；
- 中文用**字符 bigram**（"飞书推送" → 飞书/书推/推送），不依赖 jieba；
- 专有名词（含 `_ . -` 或长度 ≥ 8 的英文词）在索引里出现两次，等价于加权。

索引存 JSON，支持增量：文件 mtime + size 没变就复用旧块。
"""
import json
import math
import os
import re
from collections import Counter

from kb_chunker import chunk_file
from paths import DATA_DIR, PROJECT_ROOT

INDEX_PATH = os.path.join(DATA_DIR, "kb_index.json")

# 只索引这些目录 —— 团队知识库的边界
WHITELIST_DIRS = ("docs", "data/kb")
# 明确排除：密钥、个人任务、索引自身
SKIP_NAMES = {".env", ".env.example", "tasks.json", "tasks_dirty.json",
              "kb_index.json", "plan.json"}

CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
ASCII_RE = re.compile(r"[a-z0-9][a-z0-9_.\-]{1,}")
STOP_CHARS = set("的了在是我你他这那个和与就不都而及或一个上中下之其")

# 疑问/虚词类 bigram：它们在任何文档里都高频，留着只会让「无答案问题」也拿高分
STOP_GRAMS = {
    "什么", "怎么", "为什", "如何", "需要", "几个", "几步", "哪些", "可以",
    "时候", "一个", "这个", "那个", "的是", "是不", "不是", "没有", "多少",
    "请问", "一下", "帮我", "告诉", "我们", "你们", "他们", "有没", "么时",
}

DEFAULT_PARAMS = {"k1": 1.5, "b": 0.75, "target_chars": 600}


def tokenize(text):
    """返回词元列表；专有名词重复一次做加权。"""
    lowered = (text or "").lower()
    tokens = []

    for match in ASCII_RE.finditer(lowered):
        word = match.group(0)
        tokens.append(word)
        if "_" in word or "." in word or "-" in word or len(word) >= 8:
            tokens.append(word)          # 专有名词加权

    for run in CJK_RE.findall(text or ""):
        if len(run) == 1:
            tokens.append(run)
            continue
        for index in range(len(run) - 1):
            gram = run[index:index + 2]
            if gram[0] in STOP_CHARS and gram[1] in STOP_CHARS:
                continue
            if gram in STOP_GRAMS:
                continue
            tokens.append(gram)

    return tokens


def _is_indexable(path_rel):
    name = os.path.basename(path_rel)
    return name not in SKIP_NAMES


def collect_files(root=None):
    """收集白名单目录下的 Markdown 文件。"""
    root = root or PROJECT_ROOT
    found = []
    for folder in WHITELIST_DIRS:
        base = os.path.join(root, folder)
        if not os.path.isdir(base):
            continue
        for dirpath, _, filenames in os.walk(base):
            for name in filenames:
                if not name.lower().endswith((".md", ".markdown", ".txt")):
                    continue
                abs_path = os.path.join(dirpath, name)
                rel = os.path.relpath(abs_path, root).replace("\\", "/")
                if _is_indexable(rel):
                    found.append((rel, abs_path))
    return sorted(found)


def _load():
    if not os.path.exists(INDEX_PATH):
        return {}
    try:
        with open(INDEX_PATH, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (ValueError, OSError):
        return {}


def build(rebuild=False, root=None, verbose=True):
    """构建索引，返回 (index, report)。"""
    root = root or PROJECT_ROOT
    previous = {} if rebuild else _load()
    old_docs = {doc["path"]: doc for doc in previous.get("docs", [])}

    docs = []
    reused = rebuilt = 0
    skipped = []

    for rel, abs_path in collect_files(root):
        stat = os.stat(abs_path)
        old = old_docs.get(rel)
        if (not rebuild and old
                and int(old.get("mtime", 0)) == int(stat.st_mtime)
                and int(old.get("size", -1)) == int(stat.st_size)):
            docs.append(old)
            reused += 1
            continue

        chunks, meta = chunk_file(abs_path, root)

        # 权限粒度：文档可以自己声明不可入库
        if str(meta.get("visibility", "")).lower() in ("private", "secret", "internal-only"):
            skipped.append(rel)
            continue

        for chunk in chunks:
            # 标题也纳入词频（算两次）：标题命中通常比正文命中更相关，
            # 比如问「飞书卡片」，标题「工具三：飞书推送」应该加分
            tf = Counter(tokenize(chunk["text"]))
            tf.update(tokenize(chunk.get("heading") or ""))
            chunk["tf"] = dict(tf)
            chunk["dl"] = sum(tf.values())
        docs.append({
            "path": rel,
            "mtime": int(stat.st_mtime),
            "size": int(stat.st_size),
            "chunks": chunks,
        })
        rebuilt += 1

    # DF / IDF
    df = Counter()
    total_chunks = 0
    total_len = 0
    for doc in docs:
        for chunk in doc["chunks"]:
            total_chunks += 1
            total_len += chunk.get("dl", 0)
            for term in chunk.get("tf", {}):
                df[term] += 1

    idf = {
        term: round(math.log(1 + (total_chunks - count + 0.5) / (count + 0.5)), 6)
        for term, count in df.items()
    }
    avgdl = round(total_len / total_chunks, 3) if total_chunks else 0.0

    index = {
        "version": 1,
        "built_at": __import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "params": dict(DEFAULT_PARAMS),
        "avgdl": avgdl,
        "n_chunks": total_chunks,
        "docs": docs,
        "idf": idf,
        "stats": {
            "files": len(docs),
            "reused": reused,
            "rebuilt": rebuilt,
            "skipped": len(skipped),
            "terms": len(idf),
        },
        "skipped": skipped,
    }

    os.makedirs(os.path.dirname(INDEX_PATH), exist_ok=True)
    with open(INDEX_PATH, "w", encoding="utf-8") as handle:
        json.dump(index, handle, ensure_ascii=False, separators=(",", ":"))

    if verbose:
        print("  索引文件：{0}".format(os.path.relpath(INDEX_PATH, root)))
        print("  文档 {0} 个（复用 {1} / 重建 {2} / 跳过 {3}）· 块 {4} 个 · 词元 {5} 种".format(
            len(docs), reused, rebuilt, len(skipped), total_chunks, len(idf)))
        for path in skipped:
            print("    ⤫ 已跳过（visibility=private）：{0}".format(path))

    return index, index["stats"]


def load_index():
    data = _load()
    if not data:
        raise RuntimeError("索引不存在，请先运行：python cli\\rag_index.py")
    return data


def stale_docs(index, root=None):
    """返回「文件已改动但索引没更新」的文档列表。"""
    root = root or PROJECT_ROOT
    stale = []
    for doc in index.get("docs", []):
        abs_path = os.path.join(root, doc["path"])
        if not os.path.exists(abs_path):
            stale.append(doc["path"])
            continue
        if int(os.stat(abs_path).st_mtime) != int(doc.get("mtime", 0)):
            stale.append(doc["path"])
    return stale


if __name__ == "__main__":
    build()
