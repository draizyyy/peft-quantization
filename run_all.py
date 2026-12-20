import argparse
import json
import subprocess
import sys
from pathlib import Path

from data import MODEL, prepare_data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--length", type=int, default=128)
    p.add_argument("--val-blocks", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--accumulation", type=int, default=4)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--cache", default="cache")
    p.add_argument("--output", default="results")
    p.add_argument("--allow-adapter-mismatch", action="store_true", help="Allow exploratory aggregation; preserves a warning in validation.json")
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        p.error("Seeds must be unique")
    if min(args.steps, args.eval_every, args.val_blocks, args.batch_size, args.accumulation) < 1 or args.length < 2:
        p.error("Invalid training parameters")
    cache = Path(args.cache)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    protocol = vars(args).copy()
    protocol.pop("allow_adapter_mismatch")
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("An incompatible protocol already exists in this results folder. Choose a new --output.")
    metadata_path = cache / "metadata.json"
    if not metadata_path.exists() or not (cache / "blocks.pt").exists():
        metadata = prepare_data(cache, args.length, args.val_blocks, args.model)
    else:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (metadata["length"], metadata["validation_blocks"], metadata["model"]) != (args.length, args.val_blocks, args.model):
            raise ValueError("Cache settings differ; choose a different --cache directory")
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    (output / "data_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    for i, seed in enumerate(args.seeds):
        for bits in ([8, 4] if i % 2 == 0 else [4, 8]):
            run = output / "runs" / f"{bits}bit_seed{seed}"
            if (run / "metrics.json").exists():
                print(f"Skip completed run: {run}", flush=True)
                continue
            cmd = [sys.executable, "train.py", "--bits", str(bits), "--seed", str(seed),
                   "--steps", str(args.steps), "--eval-every", str(args.eval_every),
                   "--batch-size", str(args.batch_size), "--accumulation", str(args.accumulation),
                   "--cache", str(cache), "--output", str(run)]
            subprocess.run(cmd, check=True)
    plot_cmd = [sys.executable, "plot_results.py", "--results", str(output)]
    if args.allow_adapter_mismatch:
        plot_cmd.append("--allow-adapter-mismatch")
    subprocess.run(plot_cmd, check=True)


if __name__ == "__main__":
    main()
