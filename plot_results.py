import argparse
import csv
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


METRICS = ["initial_val_loss", "val_loss", "val_ppl", "peak_allocated_mib", "peak_reserved_mib",
           "peak_device_mib", "training_seconds", "skipped_updates"]


def load_runs(path, allow_adapter_mismatch=False):
    protocol = json.loads((path / "protocol.json").read_text(encoding="utf-8"))
    runs = {}
    configs = {}
    histories = {}
    for seed in protocol["seeds"]:
        for bits in (8, 4):
            run = path / "runs" / f"{bits}bit_seed{seed}"
            key = (bits, seed)
            runs[key] = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
            configs[key] = json.loads((run / "config.json").read_text(encoding="utf-8"))
            histories[key] = json.loads((run / "history.json").read_text(encoding="utf-8"))
            if (runs[key]["bits"], runs[key]["seed"]) != key:
                raise ValueError(f"Incorrect run identity for {run}")
            if runs[key]["steps"] != protocol["steps"]:
                raise ValueError(f"Incorrect number of steps for {run}")
    adapter_mismatches = []
    for seed in protocol["seeds"]:
        a, b = configs[8, seed], configs[4, seed]
        for key in ("batch_hash", "trainable_params", "model_revision", "dataset_revision",
                    "batch_size", "accumulation", "lr", "lora_rank", "lora_alpha", "lora_dropout"):
            if a[key] != b[key]:
                raise ValueError(f"Run pair differs in {key}, seed={seed}")
        if a["adapter_hash"] != b["adapter_hash"]:
            adapter_mismatches.append({"seed": seed, "8bit": a["adapter_hash"], "4bit": b["adapter_hash"]})
            if not allow_adapter_mismatch:
                raise ValueError(f"Run pair differs in adapter_hash, seed={seed}. "
                                 "Use --allow-adapter-mismatch only for a documented exploratory comparison.")
        for key in ("gpu", "gpu_total_mib", "cuda", "driver", "packages"):
            if a["environment"][key] != b["environment"][key]:
                raise ValueError(f"Run pair used different environment: {key}")
    first = next(iter(configs.values()))
    for cfg in configs.values():
        for key in ("gpu", "gpu_total_mib", "cuda", "driver", "packages"):
            if cfg["environment"][key] != first["environment"][key]:
                raise ValueError(f"Experiments used different environments: {key}")
        if cfg["dataset_metadata"] != first["dataset_metadata"]:
            raise ValueError("Experiments used different data")
    audit = {"paired_adapter_hash_match": not adapter_mismatches,
             "adapter_hash_mismatches": adapter_mismatches,
             "other_protocol_checks_passed": True,
             "exploratory_comparison": bool(adapter_mismatches)}
    (path / "validation.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    if adapter_mismatches:
        print("WARNING: initial adapter hashes differ; differences cannot be attributed solely to quantization.")
    return protocol, runs, configs, histories


def mean_sd(values):
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(path, allow_adapter_mismatch=False):
    protocol, runs, configs, histories = load_runs(path, allow_adapter_mismatch)
    seeds = protocol["seeds"]
    per_seed = [{k: row[k] for k in ["bits", "seed", "trainable_params", "steps", "train_targets", "val_targets", *METRICS]}
                for row in runs.values()]
    save_csv(path / "per_seed.csv", per_seed)
    summary = []
    for bits in [8, 4]:
        row = {"bits": bits, "runs": len(seeds)}
        for metric in METRICS:
            values = [runs[bits, seed][metric] for seed in seeds]
            if any(value is None for value in values):
                row[f"{metric}_mean"], row[f"{metric}_sd"] = None, None
            else:
                row[f"{metric}_mean"], row[f"{metric}_sd"] = mean_sd(values)
        summary.append(row)
    save_csv(path / "summary.csv", summary)
    (path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    deltas = []
    for seed in seeds:
        a, b = runs[8, seed], runs[4, seed]
        deltas.append({"seed": seed, "loss_delta_4_minus_8": b["val_loss"] - a["val_loss"],
                       "allocated_memory_reduction_pct": 100 * (1 - b["peak_allocated_mib"] / a["peak_allocated_mib"]),
                       "training_time_change_pct": 100 * (b["training_seconds"] / a["training_seconds"] - 1)})
    save_csv(path / "paired_differences.csv", deltas)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    colors = {8: "#345b88", 4: "#bd603e"}
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), constrained_layout=True)
    for ax, metric, ylabel in zip(axes, ["val_loss", "peak_allocated_mib", "training_seconds"],
                                 ["Validation CE, nat", "Peak allocated VRAM, MiB", "Training time, s"]):
        for i, bits in enumerate([8, 4]):
            values = [runs[bits, seed][metric] for seed in seeds]
            ax.scatter([i] * len(values), values, color=colors[bits], s=28, alpha=.7)
            avg, sd = mean_sd(values)
            ax.errorbar(i, avg, yerr=sd, color="#171717", marker="D", markersize=5, capsize=4, zorder=4)
        ax.set_xticks([0, 1], ["8-bit", "4-bit"])
        ax.set_ylabel(ylabel)
        ax.set_xlim(-.5, 1.5)
        ax.grid(axis="y", alpha=.2)
    fig.savefig(path / "comparison.png", dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.1, 3.2), constrained_layout=True)
    for bits in [8, 4]:
        points = [histories[bits, seed] for seed in seeds]
        ref_steps = [row["step"] for row in points[0]]
        if any([row["step"] for row in history] != ref_steps for history in points):
            raise ValueError("Evaluation steps differ")
        for history in points:
            ax.plot(ref_steps, [row["val_loss"] for row in history], color=colors[bits], alpha=.18, linewidth=1)
        averages = [statistics.mean(history[i]["val_loss"] for history in points) for i in range(len(ref_steps))]
        ax.plot(ref_steps, averages, color=colors[bits], marker="o", label=f"{bits}-bit")
    ax.set_xlabel("Optimizer step")
    ax.set_ylabel("Validation CE, nat")
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    fig.savefig(path / "validation_curve.png", dpi=200)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--allow-adapter-mismatch", action="store_true")
    args = parser.parse_args()
    summarize(Path(args.results), args.allow_adapter_mismatch)
