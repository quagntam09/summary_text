"""Centralized configuration for fine-tuning and inference.

This module keeps all runtime knobs in one place so the training notebook
and python scripts use the same values.
"""

from dataclasses import dataclass


@dataclass
class TrainingConfig:
    """Configuration values for summarization fine-tuning.

    Notes:
    - Keep sample limits small while debugging.
    - Increase sample limits for final training.
    """

    model_name: str = "VietAI/vit5-base"
    dataset_name: str = "vohuutridung/yuhthe-ws-vietnews"

    # Sample sizes (for quick iteration). Set to None to use full split.
    train_samples: int | None = 8000
    val_samples: int | None = 800
    test_samples: int | None = 200

    # Seq2Seq input/output lengths.
    max_source_length: int = 256
    max_target_length: int = 64
    task_prefix: str = "tóm tắt: "

    # Training hyperparameters.
    learning_rate: float = 3e-5
    weight_decay: float = 0.01
    train_batch_size: int = 4
    eval_batch_size: int = 4
    grad_accum_steps: int = 2
    num_train_epochs: int = 5
    warmup_steps: int = 300
    num_beams: int = 4

    # Infrastructure and logging.
    output_dir: str = "./vit5-vietnews-summary"
    best_model_dir: str = "./vit5-vietnews-summary/best"
    logging_steps: int = 50
    save_total_limit: int = 2
    dataloader_num_workers: int = 2

    # Reproducibility.
    seed: int = 42

    def split_expr(self, split_name: str, sample_limit: int | None) -> str:
        """Return Hugging Face split expression with optional slice."""
        if sample_limit is None:
            return split_name
        return f"{split_name}[:{sample_limit}]"
