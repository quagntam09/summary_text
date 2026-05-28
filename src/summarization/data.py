"""Dataset loading and tokenization pipeline.

This module isolates data concerns from model/training logic.
"""

from __future__ import annotations

from typing import Callable

from datasets import DatasetDict, load_dataset
from transformers import PreTrainedTokenizerBase

from .config import TrainingConfig


def _is_valid_sample(item: dict) -> bool:
    """Return True if a raw sample has non-empty source and target text."""
    article = item.get("article")
    abstract = item.get("abstract")

    if article is None or abstract is None:
        return False

    if not str(article).strip() or not str(abstract).strip():
        return False

    return True


def _build_preprocess_fn(
    tokenizer: PreTrainedTokenizerBase,
    config: TrainingConfig,
) -> Callable[[dict], dict]:
    """Create preprocess function for batched `datasets.map`.

    We prepend `task_prefix` to each article so T5-family models receive
    explicit task instruction.
    """

    def preprocess_function(examples: dict) -> dict:
        inputs = [config.task_prefix + text for text in examples["article"]]

        model_inputs = tokenizer(
            inputs,
            max_length=config.max_source_length,
            truncation=True,
            padding=False,
        )

        labels = tokenizer(
            text_target=examples["abstract"],
            max_length=config.max_target_length,
            truncation=True,
            padding=False,
        )

        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return preprocess_function


def load_raw_datasets(config: TrainingConfig) -> DatasetDict:
    """Load dataset splits with optional slicing for each split."""
    raw = DatasetDict(
        {
            "train": load_dataset(
                config.dataset_name,
                split=config.split_expr("train", config.train_samples),
            ),
            "validation": load_dataset(
                config.dataset_name,
                split=config.split_expr("validation", config.val_samples),
            ),
            "test": load_dataset(
                config.dataset_name,
                split=config.split_expr("test", config.test_samples),
            ),
        }
    )

    # Filter invalid rows once so all downstream steps are safe.
    for split_name in raw.keys():
        raw[split_name] = raw[split_name].filter(_is_valid_sample)

    return raw


def tokenize_datasets(
    raw_datasets: DatasetDict,
    tokenizer: PreTrainedTokenizerBase,
    config: TrainingConfig,
) -> DatasetDict:
    """Tokenize train/validation/test splits for Seq2Seq training."""
    preprocess_fn = _build_preprocess_fn(tokenizer, config)

    tokenized = raw_datasets.map(
        preprocess_fn,
        batched=True,
        remove_columns=raw_datasets["train"].column_names,
        desc="Tokenizing dataset",
    )

    return tokenized


def load_and_prepare_datasets(
    tokenizer: PreTrainedTokenizerBase,
    config: TrainingConfig,
) -> tuple[DatasetDict, DatasetDict]:
    """High-level helper returning both raw and tokenized datasets."""
    raw = load_raw_datasets(config)
    tokenized = tokenize_datasets(raw, tokenizer, config)
    return raw, tokenized
