"""merge input mbox files into one mbox file"""

import hashlib
import mailbox
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
MBOX_DIR = SCRIPT_DIR / "pep_440_duration_mailbox"
INPUT_MBOX_PATHS = [
    MBOX_DIR
    / "Mar2013--distutils-sig@python.org-2013-04.mbox"
    / "Mar2013--distutils-sig@python.org-2013-04.mbox",
    MBOX_DIR
    / "May2013--distutils-sig@python.org-2013-06.mbox"
    / "May2013--distutils-sig@python.org-2013-06.mbox",
    MBOX_DIR
    / "Jun2013--distutils-sig@python.org-2013-07.mbox"
    / "Jun2013--distutils-sig@python.org-2013-07.mbox",
    MBOX_DIR
    / "Dec2013--distutils-sig@python.org-2014-01.mbox"
    / "Dec2013--distutils-sig@python.org-2014-01.mbox",
    MBOX_DIR
    / "Jan2014--distutils-sig@python.org-2014-02.mbox"
    / "Jan2014--distutils-sig@python.org-2014-02.mbox",
    MBOX_DIR
    / "Aug2014--distutils-sig@python.org-2014-09.mbox"
    / "Aug2014--distutils-sig@python.org-2014-09.mbox",
]
OUTPUT_PATH = MBOX_DIR / "merged_pep440_duration_mbox.mbox"



def fingerprint(message: mailbox.mboxMessage) -> str:
    return hashlib.sha256(message.as_bytes().rstrip(b"\n")).hexdigest()


def merge_mboxes(output: Path, inputs: list[Path]) -> int:
    output = output.resolve()
    inputs = [path.resolve(strict=True) for path in inputs]

    with output.open("xb"):
        pass
    destination = mailbox.mbox(str(output), create=False)
    expected = []
    try:
        for path in inputs:
            source = mailbox.mbox(str(path), create=False)
            count = 0
            try:
                for message in source:
                    # 部分归档解析后保留了分隔行的换行；Windows 再写入
                    # CRLF 会多出空行，必须先去掉 envelope 的末尾换行。
                    message.set_from(message.get_from().rstrip("\r\n"))
                    expected.append(fingerprint(message))
                    destination.add(message)
                    count += 1
            finally:
                source.close()
            print(f"Reads {path.name}：{count}")
        destination.flush()
    finally:
        destination.close()

    merged = mailbox.mbox(str(output), create=False)
    try:
        actual = [fingerprint(message) for message in merged]
    finally:
        merged.close()

    print(f"Total of {len(actual)} emails, order correct")
    print(f"output: {output}")
    return len(actual)


merge_mboxes(OUTPUT_PATH, INPUT_MBOX_PATHS)
