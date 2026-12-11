"""Token counting with the embedding model's own tokenizer.

Chunk sizes are measured in the tokens the embedding model will see, never in characters or
words: bge-small reads at most 512 tokens and silently drops the rest (notebook 00, section 1).
"""

from functools import lru_cache

from transformers import AutoTokenizer

# [CLS] and [SEP] are added by the model around every input, so content gets 512 - 2.
SPECIAL_TOKENS = 2


class TokenCounter:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model_limit = int(self.tokenizer.model_max_length) - SPECIAL_TOKENS
        # We tokenise whole documents on purpose (to find split points): silence the
        # "sequence longer than max length" warning, the limit is enforced by the chunkers.
        self.tokenizer.model_max_length = 10**9

    def count(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def offsets(self, text: str) -> list[tuple[int, int]]:
        """Character (start, end) of every token in `text`."""
        enc = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        return [tuple(o) for o in enc["offset_mapping"]]


@lru_cache
def get_token_counter(model_name: str) -> TokenCounter:
    return TokenCounter(model_name)
