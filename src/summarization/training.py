"""Trainer construction and training arguments."""

from __future__ import annotations

import inspect

from transformers import (
    EarlyStoppingCallback,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

from .config import TrainingConfig


def build_training_args(
    config: TrainingConfig,
    use_fp16: bool,
    use_bf16: bool,
) -> Seq2SeqTrainingArguments:
    """Create training arguments tuned for stable summarization fine-tuning."""
    sig = inspect.signature(Seq2SeqTrainingArguments.__init__)

    args_dict = {
        "output_dir": config.output_dir,
        "learning_rate": config.learning_rate,
        "lr_scheduler_type": "cosine",
        "warmup_steps": config.warmup_steps,
        "per_device_train_batch_size": config.train_batch_size,
        "per_device_eval_batch_size": config.eval_batch_size,
        "gradient_accumulation_steps": config.grad_accum_steps,
        "weight_decay": config.weight_decay,
        "num_train_epochs": config.num_train_epochs,
        "predict_with_generate": True,
        "generation_max_length": config.max_target_length,
        "generation_min_length": max(8, config.max_target_length // 4),
        "generation_num_beams": config.num_beams,
        "fp16": use_fp16,
        "bf16": use_bf16,
        "optim": "adamw_torch",
        "logging_steps": config.logging_steps,
        "save_total_limit": config.save_total_limit,
        "load_best_model_at_end": True,
        "metric_for_best_model": "rougeL",
        "greater_is_better": True,
        "dataloader_num_workers": config.dataloader_num_workers,
        "report_to": "none",
        "seed": config.seed,
    }

    if "eval_strategy" in sig.parameters:
        args_dict["eval_strategy"] = "epoch"
    elif "evaluation_strategy" in sig.parameters:
        args_dict["evaluation_strategy"] = "epoch"

    if "save_strategy" in sig.parameters:
        args_dict["save_strategy"] = "epoch"

    filtered_args = {k: v for k, v in args_dict.items() if k in sig.parameters}
    return Seq2SeqTrainingArguments(**filtered_args)


def build_trainer(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    data_collator,
    tokenized_datasets,
    compute_metrics,
    config: TrainingConfig,
    use_fp16: bool,
    use_bf16: bool,
) -> Seq2SeqTrainer:
    """Create trainer with early stopping callback."""
    args = build_training_args(config, use_fp16=use_fp16, use_bf16=use_bf16)

    trainer_kwargs = {
        "model": model,
        "args": args,
        "train_dataset": tokenized_datasets["train"],
        "eval_dataset": tokenized_datasets["validation"],
        "data_collator": data_collator,
        "compute_metrics": compute_metrics,
        "callbacks": [EarlyStoppingCallback(early_stopping_patience=2)],
    }

    trainer_sig = inspect.signature(Seq2SeqTrainer.__init__)
    if "processing_class" in trainer_sig.parameters:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig.parameters:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Seq2SeqTrainer(**trainer_kwargs)
    return trainer
