from collections import Counter
import json
from pathlib import Path
import tempfile


DATA_DIR = Path(__file__).resolve().parent / "pep_440_mbox_thread_messages"
THREADS_PATH = DATA_DIR / "rebuilt_split.json"
CHANNELS_PATH = DATA_DIR / "channels.json"


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON has duplicate key: {key!r}")
        result[key] = value
    return result


def assign_channel_ids(thread_doc: dict, channel_doc: dict) -> dict:
    channels = channel_doc["channels"]
    channel_ids = {channel["id"] for channel in channels}
    mapping = channel_doc["thread_channel"]
    for subject, channel_id in mapping.items():
        if not isinstance(channel_id, str) or channel_id not in channel_ids:
            raise ValueError(f"subject: {subject!r}'s corresponding channel not found: {channel_id!r}")

    threads = []
    missing = []
    for thread in thread_doc["threads"]:
        subject = thread.get("subject")
        if not isinstance(subject, str) or subject not in mapping:
            missing.append({"id": thread["id"], "subject": subject})
        else:
            threads.append({**thread, "channel_id": mapping[subject]})
    if missing:
        raise ValueError("these threads don't have subject mapping: " + json.dumps(missing, ensure_ascii=False))
    return {**thread_doc, "threads": threads}



temporary = None
try:
    thread_doc = json.loads(THREADS_PATH.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
    channel_doc = json.loads(CHANNELS_PATH.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
    result = assign_channel_ids(thread_doc, channel_doc)
    print(f"matched {len(result['threads'])} threads")
    print(json.dumps(dict(Counter(t['channel_id'] for t in result['threads'])), ensure_ascii=False))
    
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=THREADS_PATH.parent, prefix=f"{THREADS_PATH.name}.", suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
        json.dump(result, file, ensure_ascii=False, indent=2)
        file.write("\n")
    temporary.replace(THREADS_PATH)
    print(f"updated: {THREADS_PATH}")
except (OSError, ValueError, KeyError, RuntimeError) as exc:
    raise SystemExit(f"error: {exc}") from exc
finally:
    if temporary is not None:
        temporary.unlink(missing_ok=True)


