"""Step 1: text -> token IDs -> text.

    uv run tokenizer.py "The capital of India is"    show the tokens of any text
    uv run tokenizer.py                              run the self-check
"""

import sys

import tokenizers
from huggingface_hub import hf_hub_download

MODEL_ID = "google/gemma-3-270m"


class Tokenizer:
    def __init__(self):
        # tokenizer.json holds the vocabulary (piece -> ID) and the BPE merge rules.
        # It is downloaded once, then read from ~/.cache/huggingface.
        # The download needs a Hugging Face login that has accepted Google's Gemma licence.
        path = hf_hub_download(MODEL_ID, "tokenizer.json")
        self.bpe = tokenizers.Tokenizer.from_file(path).compile()

        self.bos_id = self.bpe.token_to_id("<bos>")  # marks where the text begins
        self.eos_id = self.bpe.token_to_id("<eos>")  # the model produces it to say "the text ends here"

    def encode(self, text: str) -> list[int]:
        # Gemma was trained with <bos> at the start of every text, so the tokenizer adds it for us.
        return self.bpe.encode(text).ids

    def decode(self, ids: list[int]) -> str:
        # Special tokens such as <bos> are markers for the model, not text, so they are left out.
        return self.bpe.decode(ids, skip_special_tokens=True)

    def pieces(self, ids: list[int]) -> list[str]:
        # One string per token, special tokens included, so we can see exactly what the model sees.
        return [self.bpe.decode([i], skip_special_tokens=False) for i in ids]


def self_check(tok: Tokenizer) -> None:
    assert tok.encode("The capital of India is") == [2, 818, 5279, 529, 4673, 563]
    assert tok.encode("India") != tok.encode(" India")  # the space is part of the token
    assert tok.encode("<eos>") == [tok.bos_id, tok.eos_id] == [2, 1]
    for text in ["", " New Delhi.", "unbelievable", "नमस्ते", "🚀", "ᚠ", "a\n\n  b", "def f(x):\n\treturn x"]:
        assert tok.decode(tok.encode(text)) == text, text
    print("tokenizer self-check passed")


if __name__ == "__main__":
    tok = Tokenizer()
    if len(sys.argv) == 1:
        self_check(tok)
    else:
        ids = tok.encode(sys.argv[1])
        for token_id, piece in zip(ids, tok.pieces(ids)):
            print(f"{token_id:>7}  {piece!r}")
        print(f"\n{len(ids)} tokens, decoded back: {tok.decode(ids)!r}")
