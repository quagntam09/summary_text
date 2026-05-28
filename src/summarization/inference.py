"""Inference helper functions."""

from __future__ import annotations

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .config import TrainingConfig


def summarize_text(
    text: str,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    config: TrainingConfig,
    max_new_tokens: int | None = None,
    num_beams: int | None = None,
) -> str:
    """Generate summary text for a single article.

    Args:
        text: Input article.
        model: Fine-tuned seq2seq model.
        tokenizer: Matching tokenizer.
        config: Runtime config with prefix and lengths.
        max_new_tokens: Override for generation length.
        num_beams: Override for beam search width.
    """
    max_new_tokens = max_new_tokens or config.max_target_length
    num_beams = num_beams or config.num_beams

    model.eval()

    inputs = tokenizer(
        config.task_prefix + text,
        return_tensors="pt",
        truncation=True,
        max_length=config.max_source_length,
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            no_repeat_ngram_size=3,
            length_penalty=1.0,
        )

    return tokenizer.decode(output_ids[0], skip_special_tokens=True)
