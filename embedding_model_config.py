'''

use same revision for both model and tokenizer, don't change to main, don't run the latest version on query:
https://huggingface.co/nomic-ai/nomic-embed-text-v1.5/commit/e9b6763023c676ca8431644204f50c2b100d9aab
'''

MODEL_NAME = "nomic-ai/nomic-embed-text-v1.5"
MODEL_REVISION = "e9b6763023c676ca8431644204f50c2b100d9aab"

EXPECTED_EMBEDDING_DIM = 768
INPUT_TOKEN_LIMIT = 8150
MODEL_MAX_SEQ_LENGTH = 8192
