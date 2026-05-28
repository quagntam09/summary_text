"""Entry-point script for Vietnamese summarization fine-tuning.

Usage:
    ./venv/bin/python train_summary.py
"""

from __future__ import annotations

import torch
from transformers import set_seed

from src.summarization import (
    TrainingConfig,
    build_compute_metrics,
    build_data_collator,
    build_model,
    build_tokenizer,
    build_trainer,
    load_and_prepare_datasets,
    summarize_text,
)
from src.summarization.modeling import resolve_mixed_precision_flags


def main() -> None:
    # 1) Build config once so all components share the same settings.
    config = TrainingConfig()

    # 2) Make runs reproducible (as much as possible on GPU).
    set_seed(config.seed)

    # 3) Initialize tokenizer/model/collator.
    tokenizer = build_tokenizer(config)
    model = build_model(config)
    data_collator = build_data_collator(tokenizer, model)

    # 4) Load and tokenize datasets.
    raw_datasets, tokenized_datasets = load_and_prepare_datasets(tokenizer, config)

    # 5) Metrics + trainer.
    compute_metrics = build_compute_metrics(tokenizer)
    use_fp16, use_bf16 = resolve_mixed_precision_flags()

    trainer = build_trainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=data_collator,
        tokenized_datasets=tokenized_datasets,
        compute_metrics=compute_metrics,
        config=config,
        use_fp16=use_fp16,
        use_bf16=use_bf16,
    )

    # 6) Train and evaluate.
    trainer.train()
    test_results = trainer.evaluate(eval_dataset=tokenized_datasets["test"], metric_key_prefix="test")

    print("\n--- TEST RESULTS ---")
    print(f"ROUGE-1: {test_results.get('test_rouge1', 0):.2f}%")
    print(f"ROUGE-2: {test_results.get('test_rouge2', 0):.2f}%")
    print(f"ROUGE-L: {test_results.get('test_rougeL', 0):.2f}%")
    print(f"GEN LEN: {test_results.get('test_gen_len', 0):.2f}")

    # 7) Save best model + tokenizer.
    trainer.save_model(config.best_model_dir)
    tokenizer.save_pretrained(config.best_model_dir)
    print(f"Saved best model to: {config.best_model_dir}")

    # 8) Quick sample inference for sanity-check.
    sample_article = raw_datasets["test"][0]["article"]
    summary = summarize_text(sample_article, trainer.model, tokenizer, config)
    print("\n--- SAMPLE SUMMARY ---")
    print(summary)


if __name__ == "__main__":
    # Make CUDA deterministic settings explicit when available.
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    main()
