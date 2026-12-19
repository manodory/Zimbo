#!/usr/bin/env python3
"""
Fine-tune the installed Surya foundation OCR model on a local imagefolder.

Example:
  python fine_tune_surya.py --dataset-dir training_data/_dataset_from_ass \
    --output-dir training_data/surya_e07 --epochs 3

The result is a local Transformers checkpoint. Use it for OCR with:
  $env:SURYA_OCR_CHECKPOINT="E:\...\training_data\surya_e07"
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault(
    "MODEL_CACHE_DIR", str(Path(__file__).resolve().parent / "models")
)


def validate_dataset(dataset_dir: Path) -> tuple[int, int]:
    metadata_path = dataset_dir / "metadata.jsonl"
    images_dir = dataset_dir / "images"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing metadata.jsonl: {metadata_path}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Missing images directory: {images_dir}")

    rows = []
    missing = []
    with metadata_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {metadata_path}:{line_number}: {exc}"
                ) from exc
            if not isinstance(row.get("text"), str) or not row["text"].strip():
                raise ValueError(f"Missing text at {metadata_path}:{line_number}")
            file_name = row.get("file_name")
            if not file_name:
                raise ValueError(f"Missing file_name at {metadata_path}:{line_number}")
            image_path = dataset_dir / file_name
            if not image_path.is_file():
                missing.append(str(image_path))
            rows.append(row)

    if not rows:
        raise ValueError(f"Dataset has no rows: {dataset_dir}")
    if missing:
        preview = "\n".join(missing[:10])
        raise FileNotFoundError(
            f"{len(missing)} metadata image(s) are missing:\n{preview}"
        )
    return len(rows), len(list(images_dir.glob("*.png")))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument(
        "--pretrained-checkpoint",
        default=None,
        help="Optional local base checkpoint, otherwise use Surya's default.",
    )
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    row_count, image_count = validate_dataset(dataset_dir)
    if row_count != image_count:
        raise ValueError(
            f"Metadata/image count mismatch: {row_count} rows, "
            f"{image_count} PNG images"
        )
    if args.max_steps == 0:
        print(
            f"Dataset validation passed: {row_count} image/text pairs "
            f"are ready in {dataset_dir}"
        )
        print("Training skipped because --max-steps 0 was specified.")
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(Path(__file__).with_name("finetune_surya_local.py")),
        "--dataset_name",
        str(dataset_dir),
        "--output_dir",
        str(output_dir),
        "--per_device_train_batch_size",
        str(args.batch_size),
        "--gradient_accumulation_steps",
        str(args.gradient_accumulation),
        "--learning_rate",
        str(args.learning_rate),
        "--logging_steps",
        str(args.logging_steps),
        "--save_steps",
        str(args.save_steps),
        "--save_total_limit",
        "2",
        "--dataloader_num_workers",
        "0",
        "--report_to",
        "none",
        "--disable_tqdm",
        "true",
        "--remove_unused_columns",
        "false",
    ]
    if args.max_steps >= 0:
        command.extend(["--max_steps", str(args.max_steps)])
    else:
        command.extend(["--num_train_epochs", str(args.epochs)])
    if args.pretrained_checkpoint:
        command.extend(
            ["--pretrained_checkpoint_path", str(args.pretrained_checkpoint)]
        )

    print(
        f"Starting Surya fine-tuning on {row_count} pairs "
        f"(output: {output_dir})"
    )
    print("Command:", subprocess.list2cmdline(command))
    completed = subprocess.run(command)
    if completed.returncode != 0:
        return completed.returncode

    summary = {
        "dataset_dir": str(dataset_dir),
        "row_count": row_count,
        "output_dir": str(output_dir),
        "epochs": args.epochs,
        "max_steps": args.max_steps,
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Fine-tuning checkpoint written to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
