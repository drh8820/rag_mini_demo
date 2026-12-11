"""
Rebuild the thread based on the parent-child relationship of the emails, and simultaneously add the missing parent messages at the end of the input JSON.
"""

from collections import defaultdict
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
from pathlib import Path
import re
import tempfile


DATA_DIR = Path(__file__).resolve().parent / "pep_440_mbox_thread_messages"
INPUT_PATH = DATA_DIR / "extract_messages.json"
OUTPUT_PATH = DATA_DIR / "rebuilt_threads.json"


#提取一个邮件 ID，允许折行、空白和 ID 外的说明；不猜测多父关系。
def header_id(value):
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise ValueError("Mail's ID header must be str or null。")
    ids = re.findall(r"<[^<>\s]+>", value)
    if len(ids) > 1:
        raise ValueError(f"header has more than one id: {value!r}")
    return ids[0] if ids else value.strip() or None


def date_key(value):
    #日期仅用于比较；输出仍保留原邮件的时间字符串。
    try:
        result = parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        try:
            result = datetime.fromisoformat(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Can't parse date：{value!r}") from exc
    if result.tzinfo is None:
        raise ValueError(f"Date lacks time zone info：{value!r}")
    return result.astimezone(timezone.utc)


def rebuild_threads(document: dict) -> tuple[dict, dict, int]:
    # 复制列表，保留原消息字段和原数组顺序，不修改调用者的数据。
    messages = list(document["messages"])
    by_mail_id = {}
    numeric_ids = set()
    for message in messages:
        value = message["id"]
        if not isinstance(value, str) or not value.isascii() or not value.isdecimal():
            raise ValueError(f"Message id must be number string：{value!r}")
        number = int(value)
        if number < 1 or number in numeric_ids:
            raise ValueError(f"message id none positive or duplicate：{value}")
        numeric_ids.add(number)
        if not isinstance(message["body"], str):
            raise ValueError(f"Message {value} 's body must be str")
        mail_id = header_id(message.get("message_id"))
        if mail_id:
            if mail_id in by_mail_id:
                raise ValueError(f"Duplicate Message-ID: {mail_id}")
            by_mail_id[mail_id] = message

    next_id = max(numeric_ids, default=0) + 1
    added = 0
    
    # 先收集所有真实邮件，再补父节点，避免父邮件出现在后面时误建占位节点。
    for message in list(messages):
        parent_id = header_id(message.get("in_reply_to"))
        if parent_id and parent_id not in by_mail_id:
            placeholder = {
                "id": f"{next_id:05d}",
                "message_id": parent_id,
                "in_reply_to": None,
                "subject": None,
                "body": "",
                "date": None,
                "author": None,
                "source_file": None,
            }
            messages.append(placeholder)
            by_mail_id[parent_id] = placeholder
            next_id += 1
            added += 1

    by_id = {message["id"]: message for message in messages}
    parents = {}
    for message in messages:
        parent_id = header_id(message.get("in_reply_to"))
        parents[message["id"]] = by_mail_id[parent_id]["id"] if parent_id else None

    # 迭代找根并缓存；检测自回复或多节点循环，避免无限遍历。
    roots = {}
    groups = defaultdict(list)
    for message in messages:
        current = message["id"]
        trail = []
        visited = set()
        while current not in roots:
            if current in visited:
                raise ValueError(f"loop reference: id={current}")
            visited.add(current)
            trail.append(current)
            parent = parents[current]
            if parent is None:
                root = current
                break
            current = parent
        else:
            root = roots[current]
        for node in trail:
            roots[node] = root
        groups[root].append(message)

    threads = []
    # 按线程中最小消息 id 排列线程，使补建根节点不会改变首次出现顺序。
    ordered = sorted(groups.items(), key=lambda item: min(int(m["id"]) for m in item[1]))
    for index, (root_id, members) in enumerate(ordered, start=1):
        root = by_id[root_id]
        members.sort(key=lambda message: int(message["id"]))
        subject = root.get("subject")
        if subject is None:
            # 伪根可能在数组末尾；取除根之外按 ID 升序的第一条消息。
            next_message = next((m for m in members if m["id"] != root_id), None)
            subject = next_message.get("subject") if next_message else None
        dated_replies = [m for m in members if m["id"] != root_id and m.get("date")]
        latest = max(dated_replies, key=lambda m: (date_key(m["date"]), int(m["id"])), default=None)
        text_concat = "\n\n".join(m["body"] for m in members)
        threads.append({
            "id": f"{index:05d}",
            "root_message_id": root.get("message_id"),
            "subject": subject or "",
            "all_ids": [m["id"] for m in members],
            "all_counts": len(members),
            "start_time": root.get("date"),
            "end_time": latest["date"] if latest else None,
            "text_concat": text_concat,
            "word_count": len(text_concat.split()),
            "note": "",
        })
    return {**document, "messages": messages}, {"threads": threads}, added


def stage_json(path: Path, data: dict) -> Path:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(data, file, ensure_ascii=False, indent=2)
            file.write("\n")
        except BaseException:
            file.close()
            temporary.unlink(missing_ok=True)
            raise
    return temporary



if __name__ == "__main__":
    source = INPUT_PATH.resolve(strict=True)
    output = OUTPUT_PATH.resolve()
    original = source.read_bytes()
    updated, thread_doc, added = rebuild_threads(json.loads(original.decode("utf-8")))
    print(f"Original message: {len(updated['messages']) - added}, created parent node: {added} , totalthread: {len(thread_doc['threads'])} ")
    staged = []
    try:
        thread_temp = stage_json(output, thread_doc)
        staged.append(thread_temp)
        if added:
            message_temp = stage_json(source, updated)
            staged.append(message_temp)
            # if source.read_bytes() != original:
            #     raise RuntimeError("输入文件在处理期间被修改，已停止保存。")
            message_temp.replace(source)
        # 排他创建输出，不覆盖已有线程结果。
        with output.open("xb") as file:
            file.write(thread_temp.read_bytes())
        print(f"Output: {output}")
    finally:
        for path in staged:
            path.unlink(missing_ok=True)
