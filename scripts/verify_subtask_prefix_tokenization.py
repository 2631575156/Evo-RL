#!/usr/bin/env python
"""
Verify whether the inference-time subtask prefix prompt tokenizes consistently
with the training-time full prompt at the prefix/subtask boundary.

Specifically, we check whether the trailing space in "Subtask: " causes a
standalone "▁" token at inference, which would mismatch training (where the
space is absorbed into the first subtask token "▁align").

Outcome:
  Case A (safe):    prefix tokenization is a strict prefix of full tokenization,
                    and the first subtask token starts with a leading space ("▁").
  Case B (problem): prefix ends with a standalone "▁" token absent from training.

Usage:
    python scripts/verify_subtask_prefix_tokenization.py
    python scripts/verify_subtask_prefix_tokenization.py --tokenizer google/paligemma-3b-pt-224
"""

import argparse

from transformers import AutoTokenizer


SAMPLE_TASK = "pick coffee"
SAMPLE_STATE = "12 47 31 9 0 0 128 200"
SAMPLE_SUBTASK = "align portafilter with grouphead"


def build_prefix(task: str, state: str) -> str:
    return f"Task: {task}, State: {state}, Subtask: "


def build_full(task: str, state: str, subtask: str) -> str:
    head = f"Task: {task}, State: {state}, Subtask: "
    segment = f"{subtask};"
    return f"{head}{segment}\nAction: "


def show(label: str, ids: list[int], pieces: list[str]) -> None:
    print(f"\n=== {label} ===")
    print(f"len: {len(ids)}")
    for i, (tok_id, piece) in enumerate(zip(ids, pieces, strict=True)):
        print(f"  [{i:3d}] id={tok_id:6d}  piece={piece!r}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", default="google/paligemma-3b-pt-224")
    parser.add_argument("--add-special", action="store_true",
                        help="Include special tokens (BOS, etc.) in the comparison.")
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    print(f"Loaded tokenizer: {args.tokenizer}")
    print(f"Tokenizer class: {type(tok).__name__}")
    print(f"is_fast:         {tok.is_fast}")

    prefix_text = build_prefix(SAMPLE_TASK, SAMPLE_STATE)
    full_text = build_full(SAMPLE_TASK, SAMPLE_STATE, SAMPLE_SUBTASK)

    print("\n--- input strings ---")
    print(f"prefix_text: {prefix_text!r}")
    print(f"full_text:   {full_text!r}")

    prefix_ids = tok(prefix_text, add_special_tokens=args.add_special)["input_ids"]
    full_ids = tok(full_text, add_special_tokens=args.add_special)["input_ids"]
    prefix_pieces = tok.convert_ids_to_tokens(prefix_ids)
    full_pieces = tok.convert_ids_to_tokens(full_ids)

    show("PREFIX tokens (inference prompt)", prefix_ids, prefix_pieces)
    show("FULL tokens (training prompt)", full_ids, full_pieces)

    print("\n--- boundary analysis ---")
    is_prefix = full_ids[: len(prefix_ids)] == prefix_ids
    print(f"full_ids starts with prefix_ids: {is_prefix}")

    last_prefix_tok = prefix_pieces[-1]
    print(f"prefix last token: {last_prefix_tok!r} (id={prefix_ids[-1]})")

    if is_prefix:
        first_subtask_tok = full_pieces[len(prefix_ids)]
        first_subtask_id = full_ids[len(prefix_ids)]
        print(f"full[len(prefix)] (first 'subtask-only' token): "
              f"{first_subtask_tok!r} (id={first_subtask_id})")
    else:
        diverge_idx = next(
            (i for i in range(min(len(prefix_ids), len(full_ids))) if prefix_ids[i] != full_ids[i]),
            min(len(prefix_ids), len(full_ids)),
        )
        print(f"sequences diverge at position {diverge_idx}")
        print(f"  prefix[{diverge_idx}]: {prefix_pieces[diverge_idx]!r}")
        print(f"  full  [{diverge_idx}]: {full_pieces[diverge_idx]!r}")

    print("\n--- verdict ---")
    if is_prefix:
        first_subtask_tok = full_pieces[len(prefix_ids)]
        starts_with_space_marker = first_subtask_tok.startswith("▁")
        last_is_lone_space = last_prefix_tok == "▁"
        if not last_is_lone_space and starts_with_space_marker:
            print("CASE A (safe):")
            print("  Prefix tokenization is a strict prefix of the full prompt.")
            print("  The first subtask token already carries the leading-space marker (▁).")
            print("  Inference last-token hidden == training CE input position. No mismatch.")
        elif last_is_lone_space:
            print("CASE B (mismatch):")
            print("  Prefix ends with a STANDALONE '▁' (lone space) token.")
            print("  Training never has this token at this position; the model predicts")
            print("  the first subtask token from a position it has never been trained on.")
            print("  RECOMMENDED FIX: drop the trailing space in _build_subtask_prefix_prompt:")
            print("      f\"Task: {t}, State: {s}, Subtask:\"   # remove trailing space")
        else:
            print("UNCLEAR — prefix is a strict prefix but boundary token is unusual:")
            print(f"  last_prefix_token={last_prefix_tok!r}, first_subtask_only_token={first_subtask_tok!r}")
    else:
        print("CASE B-variant (worse):")
        print("  Prefix tokenization is NOT a sub-sequence of the full tokenization.")
        print("  Some token boundary actually shifts when the subtask text is appended.")
        print("  Inference inputs are out-of-distribution relative to training.")


if __name__ == "__main__":
    main()
