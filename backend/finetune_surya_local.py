#!/usr/bin/env python3
"""
Local Surya OCR fine-tuning entry point.

This adds the cache_position tensor required by the installed Surya
model forward pass to the upstream fine-tuning collator.
"""

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Optional

os.environ.setdefault(
    "MODEL_CACHE_DIR", str(Path(__file__).resolve().parent / "models")
)

from datasets import load_dataset
import torch
from transformers import HfArgumentParser, TrainingArguments, Trainer

from surya.common.surya import SuryaModel
from surya.common.surya.processor import SuryaOCRProcessor
from surya.common.surya.processor.schema import ImageInput, TextInput
from surya.common.surya.schema import TaskNames
from surya.common.util import get_top_scripts, SCRIPT_TOKEN_MAPPING
from surya.foundation import FoundationPredictor


OCR_MAX_IMAGE_SIZE = (1024, 512)


class SuryaOCRDataset(torch.utils.data.Dataset):
    def __init__(self, processor: SuryaOCRProcessor, dataset_name: str):
        self.hf_dataset = load_dataset(dataset_name, split="train")
        self.processor = processor

    def __len__(self) -> int:
        return len(self.hf_dataset)

    def __getitem__(self, index: int) -> dict:
        try:
            data = self.hf_dataset[index]
            image = data["image"].convert("RGB")
            import numpy as np

            image = np.asarray(image, dtype=np.float32)
            image = self.processor.scale_to_fit(
                image, max_size=OCR_MAX_IMAGE_SIZE
            )
            text = data["text"]
            scripts = get_top_scripts(text)
            gt_text = "".join(SCRIPT_TOKEN_MAPPING[script] for script in scripts)
            gt_text += text
            return {
                "task": TaskNames.ocr_with_boxes,
                "inputs": [
                    ImageInput(type="image", image=image, rotated=False),
                    TextInput(type="text", text=""),
                    TextInput(type="text", text=gt_text),
                ],
            }
        except Exception:
            import traceback

            traceback.print_exc()
            return self.__getitem__((index + 1) % len(self))


class SuryaOCRDataCollator:
    def __init__(
        self,
        processor: SuryaOCRProcessor,
        model,
        max_sequence_length: Optional[int],
    ):
        self.processor = processor
        self.model = model
        self.max_sequence_length = max_sequence_length

    def __call__(self, inputs: list) -> dict:
        processed_batch = self.processor(inputs, padding_side="right")
        if self.max_sequence_length is not None:
            processed_batch["input_ids"] = processed_batch["input_ids"][
                :, : self.max_sequence_length
            ]
            processed_batch["attention_mask"] = processed_batch["attention_mask"][
                :, : self.max_sequence_length
            ]
            processed_batch["position_ids"] = processed_batch["position_ids"][
                :, : self.max_sequence_length
            ]

        batch_size, sequence_length = processed_batch["input_ids"].shape
        processed_batch["cache_position"] = (
            torch.arange(sequence_length, dtype=torch.long)
            .unsqueeze(0)
            .expand(batch_size, -1)
        )

        image_tiles = processed_batch["image_tiles"].to(self.model.device)
        grid_thw = processed_batch["grid_thw"].to(self.model.device)
        processed_batch["image_embeddings"] = self.model.get_image_embeddings(
            pixel_values=image_tiles,
            grid_thw=grid_thw,
            encoder_chunk_size=4096,
        )

        labels = processed_batch["input_ids"].clone()
        skip_label_mask = (
            (labels == self.processor.pad_token_id)
            | (
                labels
                == self.processor.bos_token_id[TaskNames.ocr_with_boxes]
            )
            | (labels == self.processor.eoi_token_id)
            | (labels == self.processor.image_token_id)
        )
        labels[skip_label_mask] = -100
        processed_batch["labels"] = labels
        return processed_batch


@dataclass
class SuryaOCRModelArguments:
    pretrained_checkpoint_path: Optional[str] = field(default=None)


@dataclass
class SuryaOCRDataArguments:
    dataset_name: str = field(default="datalab-to/ocr_finetune_example")
    max_sequence_length: Optional[int] = field(default=None)


@dataclass
class SuryaOCRTrainingArguments(TrainingArguments):
    remove_unused_columns: bool = field(default=False)


def main() -> None:
    parser = HfArgumentParser(
        (
            SuryaOCRModelArguments,
            SuryaOCRDataArguments,
            SuryaOCRTrainingArguments,
        )
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    foundation_predictor = FoundationPredictor(
        checkpoint=model_args.pretrained_checkpoint_path
    )
    model = foundation_predictor.model
    processor = foundation_predictor.processor
    dataset = SuryaOCRDataset(processor, data_args.dataset_name)
    collator = SuryaOCRDataCollator(
        processor, model, data_args.max_sequence_length
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
    )
    trainer.train()
    trainer.save_model()
    processor.ocr_tokenizer.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    main()
