"""MiniInference: continue a prompt with Gemma 3 270M.

    uv run main.py "The capital of India is"
    uv run main.py "Once upon a time" --temperature 0.8 --top-k 50 --max-tokens 60
"""

import argparse
import time

from inference import generate
from model_loader import load_config, load_weights
from tokenizer import Tokenizer

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Continue a prompt with Gemma 3 270M.")
    parser.add_argument("prompt")
    parser.add_argument("--max-tokens", type=int, default=30)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 means greedy (default)")
    parser.add_argument("--top-k", type=int, default=None)
    args = parser.parse_args()

    tok, config, weights = Tokenizer(), load_config(), load_weights()
    prompt_ids = tok.encode(args.prompt)
    print(args.prompt, end="", flush=True)

    new_ids, shown = [], ""
    start = time.perf_counter()
    for token_id in generate(prompt_ids, weights, config, tok.eos_id,
                             args.max_tokens, args.temperature, args.top_k):
        new_ids.append(token_id)
        # Decode everything so far, and wait if the last character is still incomplete.
        text = tok.decode(new_ids)
        if not text.endswith("\ufffd"):
            print(text[len(shown):], end="", flush=True)
            shown = text
    seconds = time.perf_counter() - start

    reason = "token limit" if len(new_ids) == args.max_tokens else "<eos>"
    print(f"\n\n[{len(prompt_ids)} prompt tokens, {len(new_ids)} new tokens in {seconds:.1f}s, stopped at {reason}]")
