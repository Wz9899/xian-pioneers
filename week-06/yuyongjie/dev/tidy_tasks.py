# -*- coding: utf-8 -*-
"""一次性数据整理：把第一周遗留任务处理好。"""
import datetime
import io
import json
import shutil

PATH = r"E:\agent\LLM\data\tasks.json"
now = datetime.datetime.now()

d = json.load(io.open(PATH, encoding="utf-8"))
tasks = d["tasks"] if isinstance(d, dict) else d

# 先备份
shutil.copyfile(PATH, PATH.replace(".json", ".backup.json"))

by_id = {t["id"]: t for t in tasks}
changed = []


def touch(task, **fields):
    for key, value in fields.items():
        if key == "note":
            task["note"] = value
        else:
            task[key] = value
    changed.append(task["id"])


# T8：selftest 已经跑通并记录，标完成
touch(by_id["T8"],
      status="done",
      done_at=now.strftime("%Y-%m-%d %H:%M"),
      note="已完成：selftest 全绿（3.8 环境 15 项 / 3.12 环境 16 项），结果见各周文档")

# T3：仍然是真实缺口（401 场景确实没单独验），顺延到今天
touch(by_id["T3"],
      due="2026-12-14 20:00",
      note="（第一周遗留，顺延）错误 Key 与断网各跑一次，结果存档")

# T5：截图仍然需要（W4–W6 提交都要），顺延
touch(by_id["T5"],
      due="2026-12-15 20:00",
      note="（第一周遗留，顺延）抓工具调用与 MCP 的截图，各周提交都要用")

# T6：README 一直在维护，提交动作顺延
touch(by_id["T6"],
      due="2026-12-16 20:00",
      note="（第一周遗留，顺延）截图 + 代码，别把 .env 交上去")

# T7：周报顺延到明天中午
touch(by_id["T7"], due="2026-12-15 12:00")

# T4：个人事项，最早处理
touch(by_id["T4"], due="2026-12-14 10:00")

io.open(PATH, "w", encoding="utf-8").write(
    json.dumps(d, ensure_ascii=False, indent=2))

print("已修改：" + ", ".join(changed))
print("备份：data/tasks.backup.json")
