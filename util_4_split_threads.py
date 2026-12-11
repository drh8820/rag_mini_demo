'''
Split the email threads according to the contents of cut_points.json to meet the input requirements for embedding. Each message at each split point is classified into the subsequent segment.
按 cut_points.json 切分邮件线程，满足embedding输入限制。每个切点消息归入后段。
'''

from collections import defaultdict
import json
from pathlib import Path

from util_3_rebuild_threads import date_key


DATA_DIR = Path(__file__).resolve().parent / "pep_440_mbox_thread_messages"
REBUILD_PATH = DATA_DIR / "rebuilt_threads.json"
EXTRACT_PATH = DATA_DIR / "extract_messages.json"
CUT_POINTS_PATH = DATA_DIR / "cut_points.json"

OUTPUT_PATH = DATA_DIR / "rebuilt_split.json"


def split_threads(thread_doc: dict, message_doc: dict, cut_doc: dict) -> dict:
    threads = thread_doc["threads"]
    messages = {m["id"]: m for m in message_doc["messages"]}
    thread_ids = {t["id"] for t in threads}

    cuts = defaultdict(list)
    for entry in cut_doc["cuts"]:
        thread_id = entry["id"]
        if thread_id not in thread_ids:
            raise ValueError(f"can't find thread to split: {thread_id}")
        cuts[thread_id].append(entry["cut"])

    next_id = max(map(int, thread_ids), default=0) + 1
    originals = []
    additions = []
    for thread in threads:
        thread_id = thread["id"]
        if thread_id not in cuts:
            originals.append(thread)
            continue

        ids = thread["all_ids"]
        positions = {mid: index for index, mid in enumerate(ids)}
        boundaries = sorted(positions[cut] for cut in cuts[thread_id])

        edges = [0, *boundaries, len(ids)]
        for part, (start, stop) in enumerate(zip(edges, edges[1:]), start=1):
            segment_ids = ids[start:stop]
            members = [messages[mid] for mid in segment_ids]
            if part == 1:
                root = next((m for m in members if m["message_id"] == thread["root_message_id"]), None)
                if root is None:
                    # 原根可能是排在末尾的伪节点，使用本段第一条消息作为起点。
                    root = members[0]
                segment_id = thread_id
            else:
                root = members[0]
                segment_id = f"{next_id:05d}"
                next_id += 1

            dated = [m for m in members if m["id"] != root["id"] and m.get("date")]
            latest = max(dated, key=lambda m: (date_key(m["date"]), int(m["id"])), default=None)
            text = "\n\n".join(m["body"] for m in members)
            word_count = len(text.split())
            if word_count > 8000:
                raise ValueError(f"thread {thread_id} part {part} has {word_count} words more than 8000")
            note = f"Split from thread {thread_id}; part {part}/{len(edges) - 1}."
            segment = {
                **thread,
                "id": segment_id,
                "root_message_id": root["message_id"],
                "subject": root.get("subject") or "",
                "all_ids": segment_ids,
                "all_counts": len(segment_ids),
                "start_time": root.get("date"),
                "end_time": latest["date"] if latest else None,
                "text_concat": text,
                "word_count": word_count,
                "note": " ".join(filter(None, [thread.get("note"), note])),
            }
            (originals if part == 1 else additions).append(segment)

    return {**thread_doc, "threads": originals + additions}




thread_doc, message_doc, cut_doc = (
    json.loads(input_path.read_text(encoding="utf-8"))
    for input_path in (REBUILD_PATH, EXTRACT_PATH, CUT_POINTS_PATH)
)
result = split_threads(thread_doc, message_doc, cut_doc)
with OUTPUT_PATH.open("x", encoding="utf-8") as stream:
    json.dump(result, stream, ensure_ascii=False, indent=2)
    stream.write("\n")

print(f"Threads: {len(thread_doc['threads'])} → {len(result['threads'])}")
print(f"Output：{OUTPUT_PATH.resolve()}")


