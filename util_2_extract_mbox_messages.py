"""Extract messages from one merged mbox for the main pipeline."""

import json
import mailbox
from pathlib import Path

from spike_validator.spike_extract_threads import clean_body, raw_body


SCRIPT_DIR = Path(__file__).resolve().parent
MBOX_DIR = SCRIPT_DIR / "pep_440_duration_mailbox"
INPUT_MBOX_PATH = MBOX_DIR / "merged_pep440_duration_mbox.mbox"
OUTPUT_PATH = SCRIPT_DIR / "pep_440_mbox_thread_messages/extract_messages.json"


def extract_messages(mbox_path: Path, start_id: int = 1) -> list[dict]:
    path = Path(mbox_path).resolve(strict=True)
    messages = []
    archive = mailbox.mbox(str(path), create=False)
    try:
        for message in archive:
            messages.append({
                "id": f"{start_id + len(messages):05d}",
                "message_id": message.get("Message-ID"),
                "in_reply_to": message.get("In-Reply-To"),
                "subject": message.get("Subject"),
                "body": clean_body(raw_body(message)),
                "date": message.get("Date"),
                "author": message.get("From"),
                "source_file": path.name,
            })
    finally:
        archive.close()
    return messages



messages = extract_messages(INPUT_MBOX_PATH)
with OUTPUT_PATH.open("x", encoding="utf-8") as file:
    json.dump({"messages": messages}, file, ensure_ascii=False, indent=2)
    file.write("\n")
print(f"Total of {len(messages)} mails: {OUTPUT_PATH.resolve()}")

if messages:
    print(f"ID range: {messages[0]['id']} to {messages[-1]['id']}")



