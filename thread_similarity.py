
import json
import math

import pipeline
from embedding_model_config import EXPECTED_EMBEDDING_DIM, MODEL_NAME, MODEL_REVISION


THREAD_ID = 24
SEARCH_QUERY = "search_query: Why was pypi switched over to https?"
USER_ID = pipeline.id


# 对完整候选集计算距离和排名，再筛选目标线程。
THREAD_RANKING_SQL = """
WITH scored_threads AS MATERIALIZED (
    SELECT t.thread_id, t.embed_vector <=> %(query_vector)s::vector AS distance
    FROM threads AS t
    WHERE t.embed_vector IS NOT NULL
      AND t.embed_model = %(embed_model)s
      AND EXISTS (
          SELECT 1
          FROM channel_members AS cm
          WHERE cm.user_id = %(user_id)s
            AND cm.channel_id = t.channel_id
      )
), ranked_threads AS (
    SELECT thread_id, distance,
           ROW_NUMBER() OVER (ORDER BY distance ASC, thread_id ASC) AS rank,
           COUNT(*) OVER () AS total_threads
    FROM scored_threads
)
SELECT distance, rank, total_threads
FROM ranked_threads
WHERE thread_id = %(thread_id)s
"""


def fetch_thread_ranking(connection, thread_id: int, user_id: int, vector: list[float]) -> tuple[float, int, int]:
    pipeline.validate_user_id(user_id)
    pipeline.validate_query_vector(vector)
    with connection.cursor() as cursor:
        cursor.execute("SET TRANSACTION READ ONLY")
        cursor.execute(THREAD_RANKING_SQL, {
            "thread_id": thread_id,
            "user_id": user_id,
            "query_vector": json.dumps(vector, allow_nan=False),
            "embed_model": f"{MODEL_NAME}@{EXPECTED_EMBEDDING_DIM}",
        })
        row = cursor.fetchone()

    if row is None:
        raise ValueError(f"Thread {thread_id} not exist, not visible to user {user_id} or not embed with current model")
    distance, rank, total_threads = row
    if not math.isfinite(distance):
        raise ValueError(f"Thread {thread_id} has invalid cosine distance, check embedding")
    return distance, rank, total_threads


def main() -> None:
    # embed_question 会添加 pipeline 的查询前缀，给它传查询正文。
    query = SEARCH_QUERY.removeprefix("search_query:").lstrip()
    if not query:
        raise SystemExit("SEARCH_QUERY is empty")
    if type(THREAD_ID) is not int or not -(2**63) <= THREAD_ID < 2**63:
        raise SystemExit("THREAD_ID not PostgreSQL bigint")

    try:
        user_id = pipeline.validate_user_id(USER_ID)

        from dotenv import load_dotenv
        from sentence_transformers import SentenceTransformer

        load_dotenv(pipeline.ROOT / ".env")
        model = SentenceTransformer(MODEL_NAME, revision=MODEL_REVISION)
        vector = pipeline.embed_question(query, model)
        with pipeline.connect_database() as connection:
            distance, rank, total_threads = fetch_thread_ranking(connection, THREAD_ID, user_id, vector)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None

    print(json.dumps({
        "thread_id": THREAD_ID,
        "distance": distance,
        "cosine_similarity": 1 - distance,
        "rank": rank,
        "total_threads": total_threads,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
