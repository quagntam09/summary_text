"""Model, tokenizer, and collator construction."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    T5Tokenizer,
)

from .config import TrainingConfig


def build_tokenizer(config: TrainingConfig) -> PreTrainedTokenizerBase:
    """Load tokenizer for selected model.

    `use_fast=False` is safer for some SentencePiece-based Vietnamese models.
    """
    local_model_dir = Path(config.model_name)
    local_spiece = local_model_dir / "spiece.model"
    if local_model_dir.exists() and local_spiece.exists():
        return T5Tokenizer(vocab_file=str(local_spiece), legacy=False)

    try:
        return AutoTokenizer.from_pretrained(config.model_name, use_fast=False)
    except Exception as error:  # noqa: BLE001
        # Compatibility fallback:
        # Some combinations of `transformers` and ViT5 tokenizer metadata can fail
        # with: "argument 'vocab': 'dict' object cannot be converted to 'Sequence'".
        # Other errors can also happen on local checkpoints with broken tokenizer configs.
        if local_spiece.exists():
            tokenizer = T5Tokenizer(vocab_file=str(local_spiece), legacy=False)
            tokenizer.model_max_length = config.max_source_length
            return tokenizer

        candidates: list[str] = []
        if local_model_dir.exists():
            config_file = local_model_dir / "config.json"
            if config_file.exists():
                try:
                    config_data = json.loads(config_file.read_text(encoding="utf-8"))
                    base_repo = config_data.get("_name_or_path")
                    if (
                        isinstance(base_repo, str)
                        and base_repo.count("/") == 1
                        and not Path(base_repo).exists()
                    ):
                        candidates.append(base_repo)
                except Exception:
                    pass
        if isinstance(config.model_name, str) and config.model_name.count("/") == 1 and not Path(config.model_name).exists():
            candidates.append(config.model_name)
        candidates.append("VietAI/vit5-base")

        for repo_id in candidates:
            try:
                spiece_path = hf_hub_download(repo_id=repo_id, filename="spiece.model")
                tokenizer = T5Tokenizer(vocab_file=spiece_path, legacy=False)
                tokenizer.model_max_length = config.max_source_length
                return tokenizer
            except Exception:
                continue
        raise


def build_model(config: TrainingConfig) -> PreTrainedModel:
    """Load model and enable memory-saving options for training."""
    model = AutoModelForSeq2SeqLM.from_pretrained(config.model_name)

    # Lower VRAM usage during backward pass.
    model.gradient_checkpointing_enable()

    # Required for gradient checkpointing to work correctly while training.
    model.config.use_cache = False
    return model


def build_data_collator(
    tokenizer: PreTrainedTokenizerBase,
    model: PreTrainedModel,
) -> DataCollatorForSeq2Seq:
    """Create dynamic padding collator for seq2seq tasks.

    `pad_to_multiple_of=8` helps Tensor Core efficiency on CUDA hardware.
    """
    pad_to_multiple = 8 if torch.cuda.is_available() else None

    return DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        label_pad_token_id=-100,
        pad_to_multiple_of=pad_to_multiple,
    )


def resolve_mixed_precision_flags() -> tuple[bool, bool]:
    """Return `(use_fp16, use_bf16)` based on current CUDA capability."""
    if not torch.cuda.is_available():
        return False, False

    use_bf16 = torch.cuda.is_bf16_supported()
    use_fp16 = not use_bf16
    return use_fp16, use_bf16
