import hashlib
import json
from pathlib import Path

import torch

MODEL = "Qwen/Qwen2.5-1.5B"
DATASET = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"


def sha256_tensor(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def make_blocks(tokens, length):
    count = len(tokens) // length
    return torch.tensor(tokens[:count * length], dtype=torch.long).reshape(count, length)


def prepare_data(path, length=128, val_blocks=128, model=MODEL):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    model_revision = api.model_info(model).sha
    dataset_revision = api.dataset_info(DATASET).sha
    tokenizer = AutoTokenizer.from_pretrained(model, revision=model_revision)
    dataset = load_dataset(DATASET, DATASET_CONFIG, revision=dataset_revision)
    blocks = {}
    raw_counts = {}
    for split in ("train", "validation"):
        tokens = tokenizer("\n".join(dataset[split]["text"]), add_special_tokens=False,
                           verbose=False)["input_ids"]
        raw_counts[split] = {"rows": len(dataset[split]), "tokens": len(tokens)}
        blocks[split] = make_blocks(tokens, length)
    generator = torch.Generator().manual_seed(2026)
    indices = torch.randperm(len(blocks["validation"]), generator=generator)[:val_blocks]
    if len(indices) != val_blocks:
        raise ValueError("Not enough validation blocks")
    blocks["validation"] = blocks["validation"][indices]
    torch.save(blocks, path / "blocks.pt")
    metadata = {
        "model": model, "model_revision": model_revision,
        "dataset": DATASET, "dataset_config": DATASET_CONFIG,
        "dataset_revision": dataset_revision, "length": length,
        "raw_counts": raw_counts,
        "train_blocks": len(blocks["train"]), "validation_blocks": val_blocks,
        "train_hash": sha256_tensor(blocks["train"]),
        "validation_hash": sha256_tensor(blocks["validation"]),
        "validation_sample_seed": 2026,
    }
    (path / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def training_batches(train, seed, steps, batch_size, accumulation):
    n = steps * batch_size * accumulation
    if n > len(train):
        raise ValueError(f"Need {n} blocks, but only {len(train)} available")
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed))[:n]
    return train[order].reshape(steps, accumulation, batch_size, train.shape[1])
