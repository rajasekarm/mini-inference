"""Step 3: the forward pass. Token IDs in, one score per vocabulary entry out.

    uv run transformer.py "The capital of India is"    show the top guesses for the next token
    uv run transformer.py                              run the self-check

Shapes in the comments: T = number of tokens, H = 4 query heads.
"""

import sys

import torch
import torch.nn.functional as F

from model_loader import load_config, load_weights
from tokenizer import Tokenizer


def rms_norm(x, weight, eps):
    # Divide each row by its typical size, then apply the learned scale.
    # Gemma stores that scale as an offset from 1.
    return x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1 + weight)


def rope(x, base):
    # Treat the last dimension as pairs of numbers, and rotate each pair by position * speed.
    T, dim = x.shape[-2:]
    positions = torch.arange(T, device=x.device)
    speeds = base ** (-torch.arange(0, dim, 2, device=x.device) / dim)  # [dim/2], fast to slow
    angles = torch.outer(positions, speeds)  # [T, dim/2]
    # A pair is (number i of the first half, number i of the second half).
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * angles.cos() - b * angles.sin(),
                      b * angles.cos() + a * angles.sin()], dim=-1)


def attention(x, weights, prefix, config, is_global):
    T = x.shape[0]
    head_dim = config["head_dim"]
    eps = config["rms_norm_eps"]

    # 1. Make queries, keys and values, split into heads: [heads, T, head_dim]
    q = (x @ weights[prefix + "q_proj.weight"].T).view(T, -1, head_dim).transpose(0, 1)  # [H, T, 256]
    k = (x @ weights[prefix + "k_proj.weight"].T).view(T, -1, head_dim).transpose(0, 1)  # [1, T, 256]
    v = (x @ weights[prefix + "v_proj.weight"].T).view(T, -1, head_dim).transpose(0, 1)  # [1, T, 256]

    # 2. Normalize, then rotate by position. Values are not rotated.
    base = config["rope_theta"] if is_global else config["rope_local_base_freq"]
    q = rope(rms_norm(q, weights[prefix + "q_norm.weight"], eps), base)
    k = rope(rms_norm(k, weights[prefix + "k_norm.weight"], eps), base)

    # 3. Score every query against every key. The single key head is shared by all query heads.
    scores = q @ k.transpose(-1, -2) / config["query_pre_attn_scalar"] ** 0.5  # [H, T, T]

    # 4. Hide later tokens, and in local layers also tokens beyond the sliding window.
    position = torch.arange(T, device=x.device)
    distance = position[:, None] - position[None, :]  # row's position minus column's position
    hidden = distance < 0
    if not is_global:
        hidden = hidden | (distance >= config["sliding_window"])
    scores = scores.masked_fill(hidden, float("-inf"))

    # 5. Turn scores into weights that sum to 1, and mix the values with them.
    mixed = torch.softmax(scores, dim=-1) @ v  # [H, T, 256]

    # 6. Join the heads and project back to the hidden size.
    return mixed.transpose(0, 1).reshape(T, -1) @ weights[prefix + "o_proj.weight"].T  # [T, 640]


def mlp(x, weights, prefix):
    gate = F.gelu(x @ weights[prefix + "gate_proj.weight"].T, approximate="tanh")  # [T, 2048]
    up = x @ weights[prefix + "up_proj.weight"].T  # [T, 2048]
    return (gate * up) @ weights[prefix + "down_proj.weight"].T  # [T, 640]


def forward(ids, weights, config):
    embeddings = weights["model.embed_tokens.weight"]  # [262144, 640]
    eps = config["rms_norm_eps"]

    def norm(x, name):
        return rms_norm(x, weights[name + ".weight"], eps)

    # Look up one row per token.
    x = embeddings[torch.tensor(ids, device=embeddings.device)] * config["hidden_size"] ** 0.5  # [T, 640]

    for i, layer_type in enumerate(config["layer_types"]):
        layer = f"model.layers.{i}."
        is_global = layer_type == "full_attention"

        # Tokens share information.
        h = norm(x, layer + "input_layernorm")
        h = attention(h, weights, layer + "self_attn.", config, is_global)
        x = x + norm(h, layer + "post_attention_layernorm")

        # Each token processes what it collected.
        h = norm(x, layer + "pre_feedforward_layernorm")
        h = mlp(h, weights, layer + "mlp.")
        x = x + norm(h, layer + "post_feedforward_layernorm")

    # Compare each final row with every token's embedding: one score (logit) per vocabulary entry.
    return norm(x, "model.norm") @ embeddings.T  # [T, 262144]


def self_check(tok, weights, config):
    ids = tok.encode("The capital of India is")
    logits = forward(ids, weights, config)
    assert logits.shape == (len(ids), config["vocab_size"])
    assert tok.pieces([logits[-1].argmax().item()]) == [" Delhi"]
    # No token can see the future: cutting off the last token must not change the earlier rows.
    assert torch.allclose(forward(ids[:-1], weights, config), logits[:-1], atol=1e-2)
    print("transformer self-check passed")


if __name__ == "__main__":
    tok, config, weights = Tokenizer(), load_config(), load_weights()
    if len(sys.argv) == 1:
        self_check(tok, weights, config)
    else:
        logits = forward(tok.encode(sys.argv[1]), weights, config)
        print(f"logits {list(logits.shape)}, top guesses for the next token:")
        top = torch.softmax(logits[-1], dim=-1).topk(5)
        for p, token_id in zip(top.values.tolist(), top.indices.tolist()):
            print(f"{p:>7.1%}  {tok.pieces([token_id])[0]!r}")
