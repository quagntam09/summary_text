"""Metric utilities for summarization training/evaluation."""

from __future__ import annotations

import numpy as np
import evaluate
from transformers import PreTrainedTokenizerBase


def build_compute_metrics(tokenizer: PreTrainedTokenizerBase):
    """Build `compute_metrics` callback for `Seq2SeqTrainer`.

    Returns ROUGE-1/2/L in percentage format and generated length.
    """
    rouge_metric = evaluate.load("rouge")

    def _postprocess_text(preds: list[str], labels: list[str]) -> tuple[list[str], list[str]]:
        # Basic cleanup to avoid scoring artifacts from surrounding spaces.
        preds = [pred.strip() for pred in preds]
        labels = [label.strip() for label in labels]
        return preds, labels

    def compute_metrics(eval_preds):
        preds, labels = eval_preds

        # Some trainer backends may return a tuple.
        if isinstance(preds, tuple):
            preds = preds[0]

        # If predictions are logits (batch, seq_len, vocab_size), convert to ids.
        # This avoids decoding garbage when `predict_with_generate` is disabled/mis-set.
        if hasattr(preds, "ndim") and preds.ndim == 3:
            preds = np.argmax(preds, axis=-1)

        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)

        # Replace ignored label ids for decoding.
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        decoded_preds, decoded_labels = _postprocess_text(decoded_preds, decoded_labels)

        # Guard against fully empty generations that would force ROUGE to 0.
        # We keep placeholders minimal so metric computation doesn't crash.
        decoded_preds = [pred if pred else "<empty>" for pred in decoded_preds]
        decoded_labels = [label if label else "<empty>" for label in decoded_labels]

        result = rouge_metric.compute(
            predictions=decoded_preds,
            references=decoded_labels,
            use_stemmer=False,
        )

        pred_lens = [np.count_nonzero(pred != tokenizer.pad_token_id) for pred in preds]

        # Convert to percentage for readability.
        result = {key: round(value * 100, 4) for key, value in result.items()}
        result["gen_len"] = round(float(np.mean(pred_lens)), 4)
        return result

    return compute_metrics
