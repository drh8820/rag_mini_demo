import json
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent / "pep_440_mbox_thread_messages"
MESSAGES_PATH = DATA_DIR / "extract_messages.json"
THREADS_PATH = DATA_DIR / "rebuilt_split.json"


def assign_thread_ids(message_doc: dict, thread_doc: dict) -> dict:
    messages = message_doc["messages"]
    threads = thread_doc["threads"]
    message_ids = {message["id"] for message in messages}

    lookup = {}
    for thread in threads:
        for message_id in thread["all_ids"]:
            lookup[message_id] = thread["id"]

    missing = message_ids - lookup.keys()
    unknown = lookup.keys() - message_ids
    if missing or unknown:
        raise ValueError(
            f"message belongs to can't find thread: {sorted(missing)}"
            f"thread reference a non-exist message: {sorted(unknown)}"
        )

    return {
        **message_doc,
        "messages": [
            {**message, "thread_id": lookup[message["id"]]}
            for message in messages
        ],
    }



try:
    source = MESSAGES_PATH.resolve(strict=True)
    thread_path = THREADS_PATH.resolve(strict=True)
    original = source.read_bytes()
    thread_bytes = thread_path.read_bytes()
    
    message_doc = json.loads(original.decode("utf-8"))
    thread_doc = json.loads(thread_bytes.decode("utf-8"))
    result = assign_thread_ids(message_doc, thread_doc)
    print(f"check passed: {len(result['messages'])} messages, {len(thread_doc['threads'])} threads.")

    output = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    source.write_text(output, encoding="utf-8")
    print(f"writes to: {source}")
except (OSError, ValueError, KeyError, RuntimeError) as exc:
    raise SystemExit(f"error: {exc}") from exc


