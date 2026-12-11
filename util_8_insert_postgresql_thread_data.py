import json
import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().with_name(".env"))

with open("pep_440_mbox_thread_messages/rebuilt_split_embedded_w_subject.json", "r", encoding="utf-8") as f:
    threads = json.load(f)["threads"]

with psycopg.connect(
    host=os.environ["PGHOST"],
    port=os.environ["PGPORT"],
    dbname=os.environ["PGDATABASE"],
    user=os.environ["PGUSER"],
    password=os.environ["PGPASSWORD"],
) as conn:
    with conn.cursor() as cur:
        for thread in threads:
            cur.execute(
                """
                INSERT INTO threads (thread_id, root_message_id, subject, start_ts, end_ts, message_count, channel_id, text_concat, embed_vector, embed_model)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    thread["id"],
                    thread["root_message_id"],
                    thread["subject"],
                    thread["start_time"],
                    thread["end_time"],
                    thread["all_counts"],
                    thread["channel_id"],
                    thread["text_concat"],
                    thread["embed_vector"],
                    thread["embed_model"],
                ),
            )

# 离开连接的 with 块后，事务成功提交
print(f"成功插入 {len(threads)} 条数据")
