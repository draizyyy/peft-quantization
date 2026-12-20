import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from data import sha256_tensor, training_batches


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def adapter_hash(model):
    h = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        if parameter.requires_grad:
            h.update(name.encode())
            h.update(parameter.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def mib(n):
    return n / 1024**2


class DeviceMemorySampler:
    """Poll device-wide NVML usage; optional additional check on a dedicated GPU."""

    def __init__(self):
        self.peak = None
        self.error = None
        self.stop = threading.Event()
        self.thread = None

    def __enter__(self):
        try:
            import pynvml

            pynvml.nvmlInit()
            self.nvml = pynvml
            # Resolve a CUDA ordinal to its physical UUID (works with CUDA_VISIBLE_DEVICES).
            uuid = str(torch.cuda.get_device_properties(0).uuid)
            if not uuid.startswith("GPU-"):
                uuid = "GPU-" + uuid
            self.handle = pynvml.nvmlDeviceGetHandleByUUID(uuid)
            self.peak = 0
            self.thread = threading.Thread(target=self._poll, daemon=True)
            self.thread.start()
        except Exception as e:
            self.error = str(e)
        return self

    def _poll(self):
        while not self.stop.is_set():
            try:
                self.peak = max(self.peak, self.nvml.nvmlDeviceGetMemoryInfo(self.handle).used)
            except Exception as e:
                self.error = str(e)
                self.peak = None
                break
            self.stop.wait(0.05)

    def __exit__(self, *_):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
        if hasattr(self, "nvml"):
            self.nvml.nvmlShutdown()


@torch.no_grad()
def evaluate(model, validation, batch_size):
    model.eval()
    total_loss, total_targets = 0.0, 0
    for batch in validation.split(batch_size):
        batch = batch.cuda()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            output = model(input_ids=batch, labels=batch, use_cache=False)
        targets = batch.shape[0] * (batch.shape[1] - 1)
        total_loss += output.loss.item() * targets
        total_targets += targets
    loss = total_loss / total_targets
    return {"val_loss": loss, "val_ppl": math.exp(loss), "val_targets": total_targets}


def environment():
    packages = {}
    for name in ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "datasets", "huggingface_hub", "numpy"):
        packages[name] = importlib.metadata.version(name)
    try:
        driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).splitlines()[0]
    except Exception:
        driver = None
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": packages, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "gpu_total_mib": mib(torch.cuda.get_device_properties(0).total_memory),
            "driver": driver}


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError("An NVIDIA CUDA GPU is required for this experiment")
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache)
    metadata = json.loads((cache / "metadata.json").read_text(encoding="utf-8"))
    data = torch.load(cache / "blocks.pt", weights_only=True)
    if (sha256_tensor(data["train"]) != metadata["train_hash"] or
            sha256_tensor(data["validation"]) != metadata["validation_hash"]):
        raise RuntimeError("Cached dataset does not match metadata")
    batches = training_batches(data["train"], args.seed, args.steps, args.batch_size, args.accumulation)
    set_seed(args.seed)
    if args.bits == 8:
        quant = BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0)
    else:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.float16,
                                   bnb_4bit_use_double_quant=False)
    model = AutoModelForCausalLM.from_pretrained(
        metadata["model"], revision=metadata["model_revision"],
        quantization_config=quant, torch_dtype=torch.float16,
        device_map={"": 0}, attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    set_seed(args.seed)
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    ))
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters or any("lora_" not in n for n, p in model.named_parameters() if p.requires_grad):
        raise RuntimeError("Expected only LoRA weights to be trainable")
    config = vars(args).copy()
    config.update({"model": metadata["model"], "model_revision": metadata["model_revision"],
                   "dataset_revision": metadata["dataset_revision"], "dataset_metadata": metadata,
                   "batch_hash": sha256_tensor(batches), "adapter_hash": adapter_hash(model),
                   "trainable_params": sum(p.numel() for p in parameters), "lora_rank": 8,
                   "lora_alpha": 16, "lora_dropout": 0.0, "compute_dtype": "float16",
                   "environment": environment()})
    write_json(output / "config.json", config)
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    logs = [{"step": 0, **evaluate(model, data["validation"], args.batch_size)}]
    write_json(output / "history.json", logs)
    elapsed, peak_alloc, peak_reserved, peak_nvml = 0.0, 0, 0, None
    train_losses = []
    skipped_updates = 0
    nvml_errors = []
    for start in range(0, args.steps, args.eval_every):
        end = min(start + args.eval_every, args.steps)
        model.train()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        with DeviceMemorySampler() as sampler:
            t0 = time.perf_counter()
            for step in range(start, end):
                optimizer.zero_grad(set_to_none=True)
                micro_losses = []
                for batch in batches[step]:
                    batch = batch.cuda()
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        loss = model(input_ids=batch, labels=batch, use_cache=False).loss
                    scaler.scale(loss / args.accumulation).backward()
                    micro_losses.append(loss.detach())
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() < scale_before:
                    skipped_updates += 1
                train_losses.append(torch.stack(micro_losses).mean().item())
            torch.cuda.synchronize()
            elapsed += time.perf_counter() - t0
            peak_alloc = max(peak_alloc, torch.cuda.max_memory_allocated())
            peak_reserved = max(peak_reserved, torch.cuda.max_memory_reserved())
        if sampler.peak is not None:
            peak_nvml = max(peak_nvml or 0, sampler.peak)
        if sampler.error:
            nvml_errors.append(sampler.error)
        last_loss = sum(train_losses[start:end]) / (end - start)
        row = {"step": end, "train_loss": last_loss,
               "training_seconds_elapsed": elapsed, **evaluate(model, data["validation"], args.batch_size)}
        logs.append(row)
        write_json(output / "history.json", logs)
        print(f"{args.bits}-bit / seed {args.seed}: {end}/{args.steps}; val_loss={row['val_loss']:.4f}; time={elapsed:.1f}s", flush=True)

    final = {"bits": args.bits, "seed": args.seed, "trainable_params": config["trainable_params"],
             "initial_val_loss": logs[0]["val_loss"], "initial_val_ppl": logs[0]["val_ppl"],
             "val_loss": logs[-1]["val_loss"], "val_ppl": logs[-1]["val_ppl"],
             "training_seconds": elapsed, "peak_allocated_mib": mib(peak_alloc),
             "peak_reserved_mib": mib(peak_reserved),
             "peak_device_mib": mib(peak_nvml) if peak_nvml is not None else None,
             "nvml_errors": nvml_errors, "skipped_updates": skipped_updates,
             "steps": args.steps, "train_targets": args.steps * args.accumulation * args.batch_size * (metadata["length"] - 1),
             "val_targets": logs[-1]["val_targets"]}
    write_json(output / "metrics.json", final)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bits", type=int, required=True, choices=[4, 8])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--accumulation", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--cache", default="cache")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    if min(args.steps, args.eval_every, args.batch_size, args.accumulation) < 1:
        p.error("Steps, interval, batch size, accumulation must be positive")
    train(args)


if __name__ == "__main__":
    main()
