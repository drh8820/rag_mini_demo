import json
import math
from pathlib import Path
from sentence_transformers import SentenceTransformer


DATA_DIR = Path(__file__).resolve().parent / "pep_440_mbox_thread_messages"
INPUT_JSON = DATA_DIR / "rebuilt_split.json"
OUTPUT_JSON = DATA_DIR / "rebuilt_split_embedded_w_subject.json"
from embedding_model_config import (
    MODEL_NAME,
    MODEL_REVISION,
    EXPECTED_EMBEDDING_DIM,
    INPUT_TOKEN_LIMIT,
    MODEL_MAX_SEQ_LENGTH,
)
DOCUMENT_PREFIX = "search_document: "


def prepare_inputs(document: dict, tokenizer) -> list[tuple[dict, str, int, int]]:
    inputs = []
    oversized = []
    for thread in document["threads"]:
        # 当前语料使用 text_concat，也兼容 body_concat 字段。
        body = thread["body_concat"] if "body_concat" in thread else thread["text_concat"]
        subject = thread.get("subject") or ""
        text = f"{DOCUMENT_PREFIX}{subject}\n\n{body}" if subject else DOCUMENT_PREFIX + body
        count = len(tokenizer.encode(text, add_special_tokens=True, truncation=False))
        inputs.append((thread, text, len(body), count))
        if count > INPUT_TOKEN_LIMIT:
            oversized.append(f"{thread['id']} ({count} tokens)")
    if oversized:
        raise ValueError(f"threads surpass {INPUT_TOKEN_LIMIT} token(limit {MODEL_MAX_SEQ_LENGTH}), split first: " + ", ".join(oversized))
    return inputs


def embed_threads(document: dict, model) -> dict:
    if not 0 < INPUT_TOKEN_LIMIT < MODEL_MAX_SEQ_LENGTH:
        raise ValueError("assign limit with valid number.")
    declared_dimension = model.get_sentence_embedding_dimension()
    # print(
    #     f"预期维度={EXPECTED_EMBEDDING_DIM}，模型声明维度={declared_dimension}；"
    #     f"输入检查阈值={INPUT_TOKEN_LIMIT}，model.max_seq_length={MODEL_MAX_SEQ_LENGTH}"
    # )
    if declared_dimension != EXPECTED_EMBEDDING_DIM:
        raise ValueError(
            f"declared dimension not match {EXPECTED_EMBEDDING_DIM}"
        )
    # 安全检查使用较低阈值，模型仍保留完整上下文上限。
    model.max_seq_length = MODEL_MAX_SEQ_LENGTH
    inputs = prepare_inputs(document, model.tokenizer)
    threads = []
    for index, (thread, text, body_chars, tokens) in enumerate(inputs, start=1):
        print(
            f"[{index}/{len(inputs)}] thread_id={thread['id']} "
            f"body_chars={body_chars} input_chars={len(text)} input_tokens={tokens}",
            flush=True,
        )
        # prompt="" 禁用默认 prompt，避免重复添加已手动拼接的任务前缀。
        vector = model.encode(
            text,
            prompt="",
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        print(
            f"  embed_vector.shape={vector.shape}，expected=({EXPECTED_EMBEDDING_DIM},)",
            flush=True,
        )
        # 显式抛错，不使用会在 python -O 下被禁用的 assert。
        if vector.ndim != 1 or vector.shape != (EXPECTED_EMBEDDING_DIM,):
            raise ValueError(
                f"thread {thread['id']} vector shape: {vector.shape}，"
                f"not ({EXPECTED_EMBEDDING_DIM},)."
            )
        values = vector.tolist()
        threads.append({
            **thread,
            "embed_vector": values,
            "embed_model": f"{MODEL_NAME}@{EXPECTED_EMBEDDING_DIM}",
        })
    return {
        **document,
        "threads": threads,
        "embedding_metadata": {
            "model_name": MODEL_NAME,
            "model_revision": MODEL_REVISION,
            "document_prefix": DOCUMENT_PREFIX,
            "normalize_embeddings": True,
            "input_token_limit": INPUT_TOKEN_LIMIT,
            "max_seq_length": MODEL_MAX_SEQ_LENGTH,
            "embedding_dimension": EXPECTED_EMBEDDING_DIM,
        },
    }



input_path = INPUT_JSON.resolve(strict=True)
output_path = OUTPUT_JSON.resolve()

with input_path.open("r", encoding="utf-8") as file:
    document = json.load(file)

print(f"loading model: {MODEL_NAME} @ {MODEL_REVISION}", flush=True)
model = SentenceTransformer(MODEL_NAME, revision=MODEL_REVISION)
result = embed_threads(document, model)
with output_path.open("x", encoding="utf-8") as file:
    json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False)
    file.write("\n")
print(f"saved {len(result['threads'])} threads: {output_path}", flush=True)


