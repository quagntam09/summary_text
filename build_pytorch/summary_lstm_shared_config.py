"""Shared config for both training notebook and Tkinter inference app."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


SHARED_CONFIG_PATH = Path(__file__).resolve().parent / "summary_lstm_shared_config.json"


@dataclass(slots=True)
class SharedLSTMConfig:
    checkpoint_path: str = "seq2seq_lstm_attention_best.pt"
    dataset_name: str = "vohuutridung/yuhthe-ws-vietnews"

    train_samples_for_vocab: int = 40000
    min_freq: int = 5
    max_vocab_size: int = 40000

    min_article_tokens: int = 35
    max_article_tokens: int = 1200
    min_abstract_tokens: int = 6
    max_abstract_tokens: int = 180
    min_compression_ratio: float = 0.02
    max_compression_ratio: float = 0.80
    max_noise_char_ratio: float = 0.25
    min_article_unique_ratio: float = 0.12
    min_abstract_unique_ratio: float = 0.30
    enable_dedup: bool = True
    dedup_on_pair: bool = True
    enable_punct_noise_filter: bool = True
    punct_run_threshold: int = 3

    max_src_len: int = 256
    max_tgt_len: int = 64
    min_tgt_len: int = 8
    no_repeat_ngram_size: int = 3
    decode_top_k: int = 30
    max_token_repeats: int = 2
    decode_num_beams: int = 4
    decode_length_penalty: float = 0.9
    decode_comma_penalty: float = 0.35
    decode_block_consecutive_punct: bool = True
    postprocess_reduce_comma: bool = True
    postprocess_max_comma_ratio: float = 0.18
    no_repeat_punct: bool = True

    emb_dim: int = 256
    enc_hid_dim: int = 384
    dec_hid_dim: int = 384
    enc_dropout: float = 0.35
    dec_dropout: float = 0.30


def _coerce_by_default(default_value: Any, raw_value: Any) -> Any:
    if isinstance(default_value, bool):
        if isinstance(raw_value, str):
            normalized = raw_value.strip().lower()
            if normalized in {"1", "true", "yes", "y", "on"}:
                return True
            if normalized in {"0", "false", "no", "n", "off"}:
                return False
        return bool(raw_value)
    if isinstance(default_value, int) and not isinstance(default_value, bool):
        return int(raw_value)
    if isinstance(default_value, float):
        return float(raw_value)
    if isinstance(default_value, str):
        return str(raw_value)
    return raw_value


def _build_updates(base: SharedLSTMConfig, payload: Mapping[str, Any]) -> dict[str, Any]:
    updates: dict[str, Any] = {}
    for key, raw_value in payload.items():
        if not hasattr(base, key) or raw_value is None:
            continue
        default_value = getattr(base, key)
        try:
            updates[key] = _coerce_by_default(default_value, raw_value)
        except (TypeError, ValueError):
            continue
    return updates


def load_shared_config(path: Path | None = None) -> SharedLSTMConfig:
    target = SHARED_CONFIG_PATH if path is None else Path(path)
    cfg = SharedLSTMConfig()
    if not target.exists():
        return cfg

    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return cfg

    if not isinstance(payload, dict):
        return cfg

    updates = _build_updates(cfg, payload)
    return replace(cfg, **updates) if updates else cfg


def save_shared_config(
    config: SharedLSTMConfig | Mapping[str, Any],
    path: Path | None = None,
) -> SharedLSTMConfig:
    target = SHARED_CONFIG_PATH if path is None else Path(path)
    current = load_shared_config(path=target)

    if isinstance(config, SharedLSTMConfig):
        merged = config
    else:
        updates = _build_updates(current, config)
        merged = replace(current, **updates) if updates else current

    payload = asdict(merged)
    payload["_meta"] = {
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    }

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return merged


def sync_from_training_config(
    training_config: Any,
    *,
    checkpoint_path: str | Path | None = None,
    path: Path | None = None,
) -> SharedLSTMConfig:
    source = training_config
    updates: dict[str, Any] = {}

    mapping: tuple[tuple[str, str], ...] = (
        ("dataset_name", "dataset_name"),
        ("train_samples_for_vocab", "train_samples_for_vocab"),
        ("train_samples", "train_samples_for_vocab"),
        ("min_freq", "min_freq"),
        ("max_vocab_size", "max_vocab_size"),
        ("min_article_tokens", "min_article_tokens"),
        ("max_article_tokens", "max_article_tokens"),
        ("min_abstract_tokens", "min_abstract_tokens"),
        ("max_abstract_tokens", "max_abstract_tokens"),
        ("min_compression_ratio", "min_compression_ratio"),
        ("max_compression_ratio", "max_compression_ratio"),
        ("max_noise_char_ratio", "max_noise_char_ratio"),
        ("min_article_unique_ratio", "min_article_unique_ratio"),
        ("min_abstract_unique_ratio", "min_abstract_unique_ratio"),
        ("enable_dedup", "enable_dedup"),
        ("dedup_on_pair", "dedup_on_pair"),
        ("enable_punct_noise_filter", "enable_punct_noise_filter"),
        ("punct_run_threshold", "punct_run_threshold"),
        ("max_src_len", "max_src_len"),
        ("max_tgt_len", "max_tgt_len"),
        ("decode_min_len", "min_tgt_len"),
        ("min_tgt_len", "min_tgt_len"),
        ("decode_num_beams", "decode_num_beams"),
        ("decode_length_penalty", "decode_length_penalty"),
        ("decode_comma_penalty", "decode_comma_penalty"),
        ("decode_block_consecutive_punct", "decode_block_consecutive_punct"),
        ("postprocess_reduce_comma", "postprocess_reduce_comma"),
        ("postprocess_max_comma_ratio", "postprocess_max_comma_ratio"),
        ("no_repeat_ngram_size", "no_repeat_ngram_size"),
        ("decode_top_k", "decode_top_k"),
        ("max_token_repeats", "max_token_repeats"),
        ("no_repeat_punct", "no_repeat_punct"),
        ("emb_dim", "emb_dim"),
        ("enc_hid_dim", "enc_hid_dim"),
        ("dec_hid_dim", "dec_hid_dim"),
        ("enc_dropout", "enc_dropout"),
        ("dec_dropout", "dec_dropout"),
    )

    for source_key, target_key in mapping:
        if not hasattr(source, source_key):
            continue
        value = getattr(source, source_key)
        if value is None:
            continue
        updates[target_key] = value

    if checkpoint_path is not None:
        updates["checkpoint_path"] = str(checkpoint_path)
    elif hasattr(source, "checkpoint_path") and getattr(source, "checkpoint_path") is not None:
        updates["checkpoint_path"] = str(getattr(source, "checkpoint_path"))

    return save_shared_config(updates, path=path)
