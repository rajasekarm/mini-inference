"""Step 1: text -> token IDs -> text.

    uv run tokenizer.py "The capital of India is"    show the tokens of any text
    uv run tokenizer.py                              run the self-check
"""

import sys

import tokenizers
from huggingface_hub import hf_hub_download

MODEL_ID = "Qwen/Qwen3-0.6B-Base"


class Tokenizer:
    def __init__(self):
        # tokenizer.json holds the vocabulary (piece -> ID) and the BPE merge rules.
        # It is downloaded once, then read from ~/.cache/huggingface.
        path = hf_hub_download(MODEL_ID, "tokenizer.json")
        self.bpe = tokenizers.Tokenizer.from_file(path).compile()

        # The model produces this token to say "the text ends here".
        self.eos_id = self.bpe.token_to_id("<|endoftext|>")

    def encode(self, text: str) -> list[int]:
        return self.bpe.encode(text).ids

    def decode(self, ids: list[int]) -> str:
        # Keep special tokens such as <|endoftext|> visible, so nothing is hidden from us.
        return self.bpe.decode(ids, skip_special_tokens=False)


def self_check(tok: Tokenizer) -> None:
    assert tok.encode("The capital of India is") == [785, 6722, 315, 6747, 374]
    assert tok.encode("India") != tok.encode(" India")  # the space is part of the token
    assert tok.encode("<|endoftext|>") == [tok.eos_id] == [151643]
    for text in ["", " New Delhi.", "unbelievable", "नमस्ते", "🚀", "a\n\n  b", "def f(x):\n\treturn x"]:
        assert tok.decode(tok.encode(text)) == text, text
    print("tokenizer self-check passed")


if __name__ == "__main__":
    tok = Tokenizer()
    if len(sys.argv) == 1:
        self_check(tok)
    else:
        ids = tok.encode(sys.argv[1])
        for token_id in ids:
            print(f"{token_id:>7}  {tok.decode([token_id])!r}")
        print(f"\n{len(ids)} tokens, decoded back: {tok.decode(ids)!r}")
