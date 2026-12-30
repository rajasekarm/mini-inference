"""Step 4: choose the next token from the logits.

    uv run sampler.py "The capital of India is"    compare settings on a real prompt
    uv run sampler.py                              run the self-check
"""

import sys

import torch


def next_token_probs(logits, temperature=1.0, top_k=None):
    """Turn one row of logits into probabilities. temperature must be above 0."""
    # Dividing by a small temperature stretches the gaps between scores, so the leader wins
    # more often. A large temperature shrinks the gaps, so the choice is more even.
    logits = logits / temperature

    if top_k is not None:
        # Keep the k best scores. Minus infinity becomes probability 0 after softmax.
        best = logits.topk(min(top_k, logits.numel()))
        logits = torch.full_like(logits, float("-inf")).scatter(0, best.indices, best.values)

    return torch.softmax(logits, dim=-1)


def sample(logits, temperature=0.0, top_k=None):
    """Return the ID of the next token. temperature=0 means greedy."""
    if temperature < 0 or (top_k is not None and top_k < 1):
        raise ValueError("temperature must be 0 or more, and top_k must be 1 or more")
    if temperature == 0:
        return logits.argmax().item()  # greedy: always the highest score
    probs = next_token_probs(logits, temperature, top_k)
    return torch.multinomial(probs, num_samples=1).item()  # a weighted dice roll


def self_check():
    logits = torch.tensor([1.0, 5.0, 3.0])
    assert sample(logits) == 1
    assert torch.allclose(next_token_probs(logits), torch.tensor([0.0159, 0.8668, 0.1173]), atol=1e-4)

    # Lower temperature favours the leader, higher temperature evens things out.
    leader = [next_token_probs(logits, t)[1].item() for t in (0.5, 1.0, 2.0)]
    assert leader == sorted(leader, reverse=True)

    # Top-k removes the rest, and what is left still adds up to 1.
    top2 = next_token_probs(logits, top_k=2)
    assert top2[0] == 0 and torch.isclose(top2.sum(), torch.tensor(1.0))
    assert sample(logits, temperature=5.0, top_k=1) == 1  # one candidate left is the same as greedy

    # Many dice rolls come out in the promised proportions.
    torch.manual_seed(0)
    draws = [sample(logits, temperature=2.0) for _ in range(5000)]
    expected = next_token_probs(logits, temperature=2.0)
    for token_id in range(3):
        assert abs(draws.count(token_id) / len(draws) - expected[token_id].item()) < 0.03
    print("sampler self-check passed")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        self_check()
        sys.exit()

    from model_loader import load_config, load_weights
    from tokenizer import Tokenizer
    from transformer import forward

    tok = Tokenizer()
    logits = forward(tok.encode(sys.argv[1]), load_weights(), load_config())[-1]  # only the last row

    print(f"greedy: {tok.pieces([sample(logits)])[0]!r}")
    for temperature, top_k in [(0.5, None), (1.0, None), (2.0, None), (1.0, 5)]:
        top = next_token_probs(logits, temperature, top_k).topk(5)
        draws = [sample(logits, temperature, top_k) for _ in range(8)]
        print(f"\ntemperature={temperature}, top_k={top_k}")
        print("  top 5:   ", ", ".join(f"{piece!r} {p:.0%}" for piece, p in
                                       zip(tok.pieces(top.indices.tolist()), top.values.tolist())))
        print("  8 draws: ", ", ".join(repr(piece) for piece in tok.pieces(draws)))
