import argparse
import json
import os
import random
import time

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer


SPLIT_SEED = 1337


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tokenize HuggingFaceFW/fineweb-edu with the GPT-2 tokenizer."
    )
    parser.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu",
                        help="HuggingFace dataset name (default: HuggingFaceFW/fineweb-edu)")
    parser.add_argument("--split", default="train",
                        help="Dataset split to stream (default: train)")
    parser.add_argument("--tokenizer", default="gpt2",
                        help="Tokenizer name (default: gpt2)")
    parser.add_argument("--num-tokens", type=int, default=2_000_000_000,
                        help="Number of training tokens to save (default: 2B)")
    parser.add_argument("--val-tokens", type=int, default=2_000_000,
                        help="Number of held-out validation tokens (default: 2M)")
    parser.add_argument("--batch-docs", type=int, default=1000,
                        help="Documents tokenized per batch (default: 1000)")
    parser.add_argument("--out-dir", default="data",
                        help="Output directory for .bin files and meta.json (default: data)")
    return parser.parse_args()


def format_eta(seconds: float) -> str:
    seconds = int(max(seconds, 0))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    return f"{minutes}m{secs:02d}s"


def load_tokens(split: str = "train", out_dir: str = "data") -> np.memmap:
    """Memory-map a saved token file as a uint16 numpy array."""
    path = os.path.join(out_dir, f"{split}.bin")
    return np.memmap(path, dtype=np.uint16, mode="r")


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    train_path = os.path.join(args.out_dir, "train.bin")
    val_path = os.path.join(args.out_dir, "val.bin")
    meta_path = os.path.join(args.out_dir, "meta.json")

    print(f"Loading tokenizer '{args.tokenizer}' ...")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    eos_id = tokenizer.eos_token_id
    vocab_size = len(tokenizer)
    if vocab_size > np.iinfo(np.uint16).max + 1:
        raise ValueError(
            f"Tokenizer vocab size {vocab_size} does not fit in uint16; "
            "change the dtype in this script to uint32."
        )
    print(f"Tokenizer ready: vocab_size={vocab_size}, eos_token_id={eos_id}")

    print(f"Streaming dataset '{args.dataset}' [{args.split}] ...")
    dataset = load_dataset(args.dataset, split=args.split, streaming=True)

    rng = random.Random(SPLIT_SEED)
    total_target = args.num_tokens + args.val_tokens
    val_prob = args.val_tokens / total_target

    written_train = 0
    written_val = 0
    seen_docs = 0
    start_time = time.time()

    def reached_target() -> bool:
        return written_train >= args.num_tokens and written_val >= args.val_tokens

    def flush(texts: list[str]) -> None:
        """Tokenize a batch of documents and route them to train/val files."""
        nonlocal written_train, written_val, seen_docs
        if not texts:
            return

        batch_ids = tokenizer(texts, add_special_tokens=False)["input_ids"]
        for ids in batch_ids:
            ids.append(eos_id)  # document separator for training
            arr = np.asarray(ids, dtype=np.uint16)
            seen_docs += 1

            if written_val < args.val_tokens and rng.random() < val_prob:
                take = min(len(arr), args.val_tokens - written_val)
                val_file.write(arr[:take].tobytes())
                written_val += take
            elif written_train < args.num_tokens:
                take = min(len(arr), args.num_tokens - written_train)
                train_file.write(arr[:take].tobytes())
                written_train += take

        done = written_train + written_val
        elapsed = time.time() - start_time
        rate = done / elapsed if elapsed > 0 else 0.0
        eta = (total_target - done) / rate if rate > 0 else 0.0
        print(
            f"docs={seen_docs:,}  "
            f"train={written_train:,}/{args.num_tokens:,}  "
            f"val={written_val:,}/{args.val_tokens:,}  "
            f"({100.0 * done / total_target:.2f}%)  "
            f"{rate:,.0f} tok/s  ETA {format_eta(eta)}",
            flush=True,
        )

    interrupted = False
    try:
        with open(train_path, "wb") as train_file, open(val_path, "wb") as val_file:
            buffer: list[str] = []
            for example in dataset:
                buffer.append(example["text"])
                if len(buffer) >= args.batch_docs:
                    flush(buffer)
                    buffer.clear()
                    if reached_target():
                        break
            if buffer and not reached_target():
                flush(buffer)
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted - saving partial results ...")

    elapsed = time.time() - start_time
    if written_train < args.num_tokens or written_val < args.val_tokens:
        print(
            f"Warning: token target not fully reached "
            f"(train={written_train:,}, val={written_val:,})."
        )

    meta = {
        "dataset": args.dataset,
        "split": args.split,
        "tokenizer": args.tokenizer,
        "vocab_size": vocab_size,
        "eos_token_id": eos_id,
        "dtype": "uint16",
        "bytes_per_token": 2,
        "train_tokens": written_train,
        "val_tokens": written_val,
        "train_file": "train.bin",
        "val_file": "val.bin",
        "documents_seen": seen_docs,
        "split_seed": SPLIT_SEED,
        "interrupted": interrupted,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Done in {format_eta(elapsed)}")
    print(f"  train: {written_train:,} tokens -> {train_path} "
          f"({written_train * 2 / 1e9:.2f} GB)")
    print(f"  val:   {written_val:,} tokens -> {val_path} "
          f"({written_val * 2 / 1e6:.2f} MB)")
    print(f"  meta:  {meta_path}")
    print(
        'Load with: np.memmap("data/train.bin", dtype=np.uint16, mode="r")'
    )


if __name__ == "__main__":
    main()
