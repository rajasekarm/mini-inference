"""Step 5: generate text one token at a time.

    uv run inference.py    run the self-check (use main.py to generate text)
"""

from sampler import sample
from transformer import forward


def generate(ids, weights, config, eos_id, max_tokens=30, temperature=0.0, top_k=None):
    """Yield new token IDs one by one, until the model says <eos> or max_tokens is reached."""
    ids = list(ids)
    for _ in range(max_tokens):
        # There is no KV cache: every step recomputes the whole sequence, so steps get slower.
        logits = forward(ids, weights, config)
        next_id = sample(logits[-1], temperature, top_k)  # the last row predicts the next token
        if next_id == eos_id:
            return
        yield next_id
        ids.append(next_id)  # autoregressive: the output becomes part of the next input


def self_check():
    from model_loader import load_config, load_weights
    from tokenizer import Tokenizer

    tok, config, weights = Tokenizer(), load_config(), load_weights()
    ids = tok.encode("The capital of India is")

    out = list(generate(ids, weights, config, tok.eos_id, max_tokens=5))
    assert len(out) == 5 and tok.decode(out).startswith(" Delhi")
    # Generating is the same as asking for one token, appending it, and asking again.
    again = list(generate(ids + out[:2], weights, config, tok.eos_id, max_tokens=3))
    assert out[:2] + again == out
    # Pretend the third token means "end": generation must stop just before it.
    assert list(generate(ids, weights, config, out[2], max_tokens=5)) == out[:out.index(out[2])]
    print("inference self-check passed")


if __name__ == "__main__":
    self_check()
