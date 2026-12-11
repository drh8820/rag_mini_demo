import json
import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().with_name(".env"))

with open("pep_440_mbox_thread_messages/extract_messages.json", "r", encoding="utf-8") as f:
    messages = json.load(f)["messages"]

with psycopg.connect(
    host=os.environ["PGHOST"],
    port=os.environ["PGPORT"],
    dbname=os.environ["PGDATABASE"],
    user=os.environ["PGUSER"],
    password=os.environ["PGPASSWORD"],
) as conn:
    with conn.cursor() as cur:
        for message in messages:
            cur.execute(
                """
                INSERT INTO messages (message_id, self_message_id, in_reply_to_id, subject, body, created_ts, author_name, thread_id)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    message["id"],
                    message["message_id"],
                    message["in_reply_to"],
                    message["subject"],
                    message["body"],
                    message["date"],
                    message["author"],
                    message["thread_id"],
                ),
            )

# 离开连接的 with 块后，事务成功提交
print(f"成功插入 {len(messages)} 条数据")
