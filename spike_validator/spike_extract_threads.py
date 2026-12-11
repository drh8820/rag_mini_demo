'''
Extract thread and messages used for the spike of validator.
'''

import email.utils
import json
import mailbox
import re
import sys
from datetime import timezone
from pathlib import Path

OUTPUT_PATH = "corpus_spike.json"
MBOX_FILE = "distutils-sig@python.org-2013-05.mbox/distutils-sig@python.org-2013-05.mbox"


# name the threads that you want to extract as a whole
THREAD_KEYWORDS = [
    "vs JSON vs YAML",
    "Deprecate Author-email",
    "Are chained comparisons", 
    "Replacing pkg_resources" 
]
MIN_BODY_CHARS = 20

# normalize the subject
def norm_subject(raw):
    s = re.sub(r"\s+", " ", raw).strip()
    s = re.sub(r"^((Re|RE)\s*:\s*)+", "", s)
    s = re.sub(r"^\[[^\]]{1,1000}\]\s*", "", s)
    s = re.sub(r"^((Re|RE)\s*:\s*)+", "", s)
    return s.strip()

# extract the text/plain body from a mail
# all mails are: Content-Type: multipart/mixed; boundary="===============2703594248983651836=="
def raw_body(msg):
    out = []
    
    for part in msg.walk():
        if part.get_content_type() == "text/plain":
            try:
                out.append(part.get_payload(decode=True).decode("utf-8", "replace"))
            except Exception:
                pass
    return "\n".join(out)

SIG_START = re.compile(r"^(--\s*$|-{5,}\s*$|_{10,}\s*$)") # end of body, before signature ex.-----------------Donald Stufft
MAILMAN = re.compile(r"(mail\.python\.org/mailman|Distutils-SIG maillist|^Distutils-SIG@)", re.I)
ATTRIB = re.compile(r"^On .{8,100}(wrote|writes):\s*$") # on ... wrotes/writes: --8 char minimum
ATTRIB2 = re.compile(r"^\S.{0,80}<[^>]+>\s+(writes|wrote):\s*$") # Vinay Sajip <vinay@example.com> wrote:
PGP = re.compile(r"^(PGP:|-----BEGIN PGP)", re.I)


def clean_body(text):
    lines = []
    for line in text.splitlines():
        st = line.strip()
        if st.startswith(">") or st.startswith("|"): # reply mail
            continue                      
        if ATTRIB.match(st) or ATTRIB2.match(st):
            continue                      
        if MAILMAN.search(st) or PGP.match(st):
            continue                      
        if SIG_START.match(st):
            break                         
        lines.append(line.rstrip())
    txt = "\n".join(lines)
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    return txt.strip()


if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent
    output_path = script_dir / OUTPUT_PATH
    wanted = [w.lower() for w in THREAD_KEYWORDS]
    buckets = {w: [] for w in wanted}
    seen_mid = set()

    path = script_dir / MBOX_FILE

    mb = mailbox.mbox(path, create=False)
    for msg in mb:
        subj = norm_subject(msg.get("Subject"))
        low = subj.lower()
        hit = next((w for w in wanted if w in low), None)
        if hit is None:
            continue
        mid = msg.get("Message-ID").strip()
        seen_mid.add(mid)
        body = clean_body(raw_body(msg))
        if len(body) < MIN_BODY_CHARS:
            continue
        try:
            dt = email.utils.parsedate_to_datetime(msg.get("Date", ""))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            iso = dt.astimezone(timezone.utc).isoformat()
        except Exception:
            dt, iso = None, None
        buckets[hit].append({
            "_sort": dt,
            "subject": subj,
            "author": email.utils.parseaddr(msg.get("From", ""))[1],
            "date": iso,
            "message_id": mid,
            "body": body,
            "source_file": path.name,
        })

    mb.close()
    messages, threads = [], []

    for ti, w in enumerate(wanted, start=1):
        items = buckets[w]
        items.sort(key=lambda r: (r["_sort"] is None, r["_sort"]))
        if not items:
            print(f"Thread '{w}' does not hit", file=sys.stderr)
            continue

        tkey = f"T{ti}"
        ids = []
        for mi, it in enumerate(items, start=1):
            it.pop("_sort")
            mid_short = f"{tkey}-{mi:02d}"
            it["id"] = mid_short
            it["thread"] = tkey
            it["position"] = mi
            messages.append(it)
            ids.append(mid_short)
        threads.append({
            "id": tkey,
            "subject": items[0]["subject"],
            "match": w,
            "message_ids": ids,
            "started_at": items[0]["date"],
            "ended_at": items[-1]["date"],
            "message_count": len(ids),
            "body_concat": "\n".join(
                f"{it['author']}: {it['body']}" for it in items
            ),
        })

    doc = {
        "source": "distutils-sig mailing list archive",
        "threads": threads,
        "messages": messages,
    }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
    print(f"Output to {output_path}")
    print(f"  Total Threads: {len(threads)} , Total Messages: {len(messages)}")

    for t in threads:
        start = (t["started_at"] or "unknown")[:10]
        end = (t["ended_at"] or "unknown")[:10]
        print(f"  [{t['id']}] {t['message_count']:3d} messages  "
                f"{start} → {end}  {t['subject'][:60]}")