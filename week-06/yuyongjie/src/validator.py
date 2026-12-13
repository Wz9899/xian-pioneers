# -*- coding: utf-8 -*-
"""validator.py — 零依赖的 JSON Schema 子集校验器。

为什么不用 `jsonschema`：项目一直是「只依赖 httpx」，为了一个校验器引一个库
不划算。工具参数用到的 schema 特性很有限，手写 100 行就够。

支持的关键字：
    type / required / enum / properties / items
    maxLength / minLength / minimum / maximum / maxItems

**策略是「宽松」**：未知字段不报错（模型多传字段很常见，报错只会白白回灌一轮），
但必填缺失、类型错误、枚举越界一律拦下。
"""

_TYPE_NAMES = {
    "string": "字符串", "integer": "整数", "number": "数字",
    "boolean": "布尔", "array": "数组", "object": "对象", "null": "空值",
}


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_type(value, expected):
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return _is_number(value)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "null":
        return value is None
    return True                      # 未知类型不拦


def _actual_name(value):
    if value is None:
        return "空值"
    if isinstance(value, bool):
        return "布尔"
    if isinstance(value, int):
        return "整数"
    if isinstance(value, float):
        return "数字"
    if isinstance(value, str):
        return "字符串"
    if isinstance(value, list):
        return "数组"
    if isinstance(value, dict):
        return "对象"
    return type(value).__name__


def _walk(value, schema, path, errors):
    if not isinstance(schema, dict):
        return

    expected = schema.get("type")
    if expected and not _check_type(value, expected):
        errors.append("{0}: 应为 {1}，实际是 {2}".format(
            path, _TYPE_NAMES.get(expected, expected), _actual_name(value)))
        return                       # 类型都不对，后面的校验没有意义

    if "enum" in schema and value not in schema["enum"]:
        errors.append("{0}: 值 {1!r} 不在允许范围 {2}".format(
            path, value, schema["enum"]))
        return

    if isinstance(value, str):
        limit = schema.get("maxLength")
        if limit is not None and len(value) > limit:
            errors.append("{0}: 长度 {1} 超过上限 {2}".format(path, len(value), limit))
        floor = schema.get("minLength")
        if floor is not None and len(value) < floor:
            errors.append("{0}: 长度 {1} 少于下限 {2}".format(path, len(value), floor))

    if _is_number(value):
        low = schema.get("minimum")
        high = schema.get("maximum")
        if low is not None and value < low:
            errors.append("{0}: {1} 小于最小值 {2}".format(path, value, low))
        if high is not None and value > high:
            errors.append("{0}: {1} 大于最大值 {2}".format(path, value, high))

    if isinstance(value, dict):
        for required in schema.get("required") or []:
            if required not in value:
                errors.append("{0}: 缺少必填字段 {1}".format(path, required))
        properties = schema.get("properties") or {}
        for key, item in value.items():
            if key in properties:
                _walk(item, properties[key], "{0}.{1}".format(path, key), errors)
            # 宽松策略：schema 里没声明的字段直接忽略

    if isinstance(value, list):
        max_items = schema.get("maxItems")
        if max_items is not None and len(value) > max_items:
            errors.append("{0}: 元素 {1} 个超过上限 {2}".format(path, len(value), max_items))
        items = schema.get("items")
        if items:
            for index, item in enumerate(value):
                _walk(item, items, "{0}[{1}]".format(path, index), errors)


def validate(instance, schema):
    """返回错误信息列表；空列表表示通过。"""
    errors = []
    _walk(instance, schema or {}, "$", errors)
    return errors


def is_valid(instance, schema):
    return not validate(instance, schema)
