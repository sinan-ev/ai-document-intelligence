"""Conservative admission budget for the locally observed Groq tier."""

import json
import os
from functools import lru_cache

from app.core.config import PROJECT_ROOT

TOKEN_LIMIT = 8000
# Serializing the schema and messages counts visible protocol data. Reserve
# additional tokens for the provider's framing, which is not locally visible.
FRAMING_RESERVE = 256


@lru_cache(maxsize=1)
def encoder():
    import tiktoken

    os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(PROJECT_ROOT / ".cache/gpt-oss-tokenizer"))
    return tiktoken.get_encoding("o200k_harmony")


def token_count(value):
    return len(encoder().encode_ordinary(json.dumps(value, ensure_ascii=False, separators=(",", ":"))))


def request_tokens(request):
    return token_count(request["messages"]) + token_count(request["response_format"]) + FRAMING_RESERVE
