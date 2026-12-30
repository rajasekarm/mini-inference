"""Step 2: load the model's config (sizes) and weights (learned numbers).

    uv run model_loader.py    print the config and every kind of tensor, and check them
"""

import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from tokenizer import MODEL_ID

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def load_config() -> dict:
    return json.loads(Path(hf_hub_download(MODEL_ID, "config.json")).read_text())


def load_weights(device: str = DEVICE) -> dict[str, torch.Tensor]:
    # Just a dictionary: tensor name -> tensor. The file holds numbers, not computation.
    # The tensors have requires_grad=False, so they are already frozen.
    weights = load_file(hf_hub_download(MODEL_ID, "model.safetensors"), device=device)
    # The file uses bfloat16 (2 bytes per number). We compute in float32 (4 bytes), which holds
    # the same values exactly, takes twice the memory and rounds less during the forward pass.
    return {name: tensor.float() for name, tensor in weights.items()}


def self_check(config: dict, weights: dict[str, torch.Tensor]) -> None:
    hidden = config["hidden_size"]
    q_size = config["num_attention_heads"] * config["head_dim"]
    kv_size = config["num_key_value_heads"] * config["head_dim"]
    mlp_size = config["intermediate_size"]

    # The config predicts the shape of every weight. PyTorch stores a matrix as [output, input].
    layer_shapes = {
        "input_layernorm": [hidden],
        "self_attn.q_proj": [q_size, hidden],
        "self_attn.k_proj": [kv_size, hidden],
        "self_attn.v_proj": [kv_size, hidden],
        "self_attn.o_proj": [hidden, q_size],
        "self_attn.q_norm": [config["head_dim"]],
        "self_attn.k_norm": [config["head_dim"]],
        "post_attention_layernorm": [hidden],
        "pre_feedforward_layernorm": [hidden],
        "post_feedforward_layernorm": [hidden],
        "mlp.gate_proj": [mlp_size, hidden],
        "mlp.up_proj": [mlp_size, hidden],
        "mlp.down_proj": [hidden, mlp_size],
    }
    expected = {
        "model.embed_tokens.weight": [config["vocab_size"], hidden],
        "model.norm.weight": [hidden],
    }
    for i in range(config["num_hidden_layers"]):
        for name, shape in layer_shapes.items():
            expected[f"model.layers.{i}.{name}.weight"] = shape

    assert {name: list(t.shape) for name, t in weights.items()} == expected
    assert not any(t.requires_grad for t in weights.values())  # frozen
    print("model_loader self-check passed")


if __name__ == "__main__":
    config = load_config()
    weights = load_weights()

    for key in ["vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads",
                "num_key_value_heads", "head_dim", "intermediate_size", "sliding_window"]:
        print(f"{key:<22} {config[key]:>8,}")

    print("\nTensors (layer 0 stands for all layers, which have the same shapes):")
    for name, tensor in weights.items():
        if ".layers." not in name or ".layers.0." in name:
            print(f"  {name:<50} {list(tensor.shape)}")

    params = sum(t.numel() for t in weights.values())
    size = sum(t.nbytes for t in weights.values())
    first = weights["model.embed_tokens.weight"]
    print(f"\n{len(weights)} tensors, {params:,} parameters, {size / 1e9:.2f} GB, {first.dtype} on {first.device}")
    self_check(config, weights)
