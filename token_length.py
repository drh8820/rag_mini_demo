'''
checks every threads token length to see whether they surpass 8150
'''
import json
from pathlib import Path

from transformers import AutoTokenizer


JSON_PATH = (
    Path(__file__).resolve().parent
    / "pep_440_mbox_thread_messages"
    / "rebuilt_split.json"
)
from embedding_model_config import (
    MODEL_NAME,
    MODEL_REVISION,
    INPUT_TOKEN_LIMIT,
    MODEL_MAX_SEQ_LENGTH,
)


def check_threads(threads: list[dict], tokenizer) -> list[dict]:
    results = []
    for thread in threads:
        # 沿用原模板：正文加 search_document 前缀，并计入特殊 token。
        input_text = "search_document: " + thread["text_concat"]
        token_ids = tokenizer.encode(
            input_text,
            add_special_tokens=True,
            truncation=False,  # 不截断，才能检查实际长度
        )
        results.append({"id": thread["id"], "token_count": len(token_ids)})
    return results


def main():
    with JSON_PATH.open("r", encoding="utf-8") as file:
        threads = json.load(file)["threads"]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    results = check_threads(threads, tokenizer)
    print(f"输入文件：{JSON_PATH}")
    print(f"已检查 {len(results)} 个线程（包含前缀及特殊 token）。")
    oversized = [row for row in results if row["token_count"] > INPUT_TOKEN_LIMIT]
    print(f"超过安全检查阈值 {INPUT_TOKEN_LIMIT} token 的线程（模型上限 {MODEL_MAX_SEQ_LENGTH}）：")
    for row in oversized:
        print(f"thread_id={row['id']}，token_count={row['token_count']}")
    print(f"共 {len(oversized)} 个线程超限。")
    if results:
        longest = max(results, key=lambda row: row["token_count"])
        print(f"最长线程：{longest['id']}，{longest['token_count']} token。")


if __name__ == "__main__":
    main()
