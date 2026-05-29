"""Tkinter app for Vietnamese summarization with Seq2Seq LSTM + Attention.

This app is independent from existing apps/files in the repository.
It loads checkpoint from `summary_training.ipynb` training output.

Usage:
    ./venv/bin/python summary_lstm_tkinter_app.py
"""

from __future__ import annotations

import json
import random
import re
import threading
import tkinter as tk
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import torch
import torch.nn as nn
from datasets import load_dataset
from underthesea import word_tokenize


APP_TITLE = "Vietnamese Summarization (LSTM + Attention)"

PAD_IDX = 0
SOS_IDX = 1
EOS_IDX = 2
UNK_IDX = 3

SPECIAL_TOKENS = {
    "<PAD>": PAD_IDX,
    "<SOS>": SOS_IDX,
    "<EOS>": EOS_IDX,
    "<UNK>": UNK_IDX,
}

DEFAULT_DATASET_NAME = "vohuutridung/yuhthe-ws-vietnews"
DEFAULT_TRAIN_SAMPLES_FOR_VOCAB = 10000
DEFAULT_MIN_FREQ = 5
DEFAULT_MAX_VOCAB_SIZE = 30000
VOCAB_CACHE_VERSION = 2

# Must match the data-quality filter used when training checkpoint in notebook.
DEFAULT_MIN_ARTICLE_TOKENS = 35
DEFAULT_MAX_ARTICLE_TOKENS = 1200
DEFAULT_MIN_ABSTRACT_TOKENS = 6
DEFAULT_MAX_ABSTRACT_TOKENS = 180
DEFAULT_MIN_COMPRESSION_RATIO = 0.02
DEFAULT_MAX_COMPRESSION_RATIO = 0.80
DEFAULT_MAX_NOISE_CHAR_RATIO = 0.25
DEFAULT_MIN_ARTICLE_UNIQUE_RATIO = 0.12
DEFAULT_MIN_ABSTRACT_UNIQUE_RATIO = 0.30
DEFAULT_ENABLE_DEDUP = True
DEFAULT_DEDUP_ON_PAIR = True
DEFAULT_ENABLE_PUNCT_NOISE_FILTER = True
DEFAULT_PUNCT_RUN_THRESHOLD = 3

DEFAULT_MAX_SRC_LEN = 180
DEFAULT_MAX_TGT_LEN = 72
DEFAULT_MIN_TGT_LEN = 14
DEFAULT_NO_REPEAT_NGRAM_SIZE = 3
DEFAULT_DECODE_TOP_K = 30
DEFAULT_MAX_TOKEN_REPEATS = 2
DEFAULT_DECODE_NUM_BEAMS = 4
DEFAULT_DECODE_LENGTH_PENALTY = 1.1
DEFAULT_DECODE_COMMA_PENALTY = 0.35
DEFAULT_DECODE_BLOCK_CONSECUTIVE_PUNCT = True
DEFAULT_POSTPROCESS_REDUCE_COMMA = True
DEFAULT_POSTPROCESS_MAX_COMMA_RATIO = 0.18

DEFAULT_EMB_DIM = 256
DEFAULT_ENC_HID_DIM = 256
DEFAULT_DEC_HID_DIM = 256
DEFAULT_ENC_DROPOUT = 0.4
DEFAULT_DEC_DROPOUT = 0.3

DEFAULT_NO_REPEAT_PUNCT = True


def normalize_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^\w\s\.\,\?\!]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_vi(text: str) -> list[str]:
    normalized = normalize_text(text)
    if not normalized:
        return []
    tokenized = word_tokenize(normalized, format="text")
    return tokenized.split()


def normalize_for_filter(text: str) -> str:
    text = str(text).lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def noise_char_ratio(text: str) -> float:
    chars = [ch for ch in str(text) if not ch.isspace()]
    if not chars:
        return 1.0

    allowed_punct = {".", ",", ";", ":", "!", "?", "%", "/", "-", "(", ")", "[", "]", "\"", "'", "&", "+", "_"}
    noisy = 0
    for ch in chars:
        if ch.isalnum() or ch in allowed_punct:
            continue
        noisy += 1
    return noisy / len(chars)


def unique_token_ratio(tokens: list[str]) -> float:
    if not tokens:
        return 0.0
    return len(set(tokens)) / len(tokens)


def has_noisy_punctuation_pattern(text: str, run_threshold: int) -> bool:
    if re.search(rf"[,.;:!?]{{{max(3, run_threshold)},}}", text):
        return True
    if re.search(r"(?:[,.]\s*){3,}", text):
        return True
    if re.search(r",\s*\.", text) or re.search(r"\.\s*,", text):
        return True
    return False


class VietnameseVocab:
    def __init__(self) -> None:
        self.word2idx = dict(SPECIAL_TOKENS)
        self.idx2word = {idx: token for token, idx in SPECIAL_TOKENS.items()}

    def add_token(self, token: str) -> None:
        if token in self.word2idx:
            return
        idx = len(self.word2idx)
        self.word2idx[token] = idx
        self.idx2word[idx] = token

    def stoi(self, token: str) -> int:
        return self.word2idx.get(token, UNK_IDX)

    def itos(self, idx: int) -> str:
        return self.idx2word.get(int(idx), "<UNK>")

    def __len__(self) -> int:
        return len(self.word2idx)


def build_or_load_vocab(
    dataset_name: str,
    train_samples: int,
    min_freq: int,
    max_vocab_size: int,
    min_article_tokens: int,
    max_article_tokens: int,
    min_abstract_tokens: int,
    max_abstract_tokens: int,
    min_compression_ratio: float,
    max_compression_ratio: float,
    max_noise_char_ratio: float,
    min_article_unique_ratio: float,
    min_abstract_unique_ratio: float,
    enable_dedup: bool,
    dedup_on_pair: bool,
    enable_punct_noise_filter: bool,
    punct_run_threshold: int,
    cache_path: Path,
    status_cb,
) -> VietnameseVocab:
    if cache_path.exists():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        meta = payload.get("meta", {})
        if (
            int(meta.get("cache_version", -1)) == VOCAB_CACHE_VERSION
            and
            meta.get("dataset_name") == dataset_name
            and int(meta.get("train_samples", -1)) == int(train_samples)
            and int(meta.get("min_freq", -1)) == int(min_freq)
            and int(meta.get("max_vocab_size", -1)) == int(max_vocab_size)
            and int(meta.get("min_article_tokens", -1)) == int(min_article_tokens)
            and int(meta.get("max_article_tokens", -1)) == int(max_article_tokens)
            and int(meta.get("min_abstract_tokens", -1)) == int(min_abstract_tokens)
            and int(meta.get("max_abstract_tokens", -1)) == int(max_abstract_tokens)
            and float(meta.get("min_compression_ratio", -1.0)) == float(min_compression_ratio)
            and float(meta.get("max_compression_ratio", -1.0)) == float(max_compression_ratio)
            and float(meta.get("max_noise_char_ratio", -1.0)) == float(max_noise_char_ratio)
            and float(meta.get("min_article_unique_ratio", -1.0)) == float(min_article_unique_ratio)
            and float(meta.get("min_abstract_unique_ratio", -1.0)) == float(min_abstract_unique_ratio)
            and bool(meta.get("enable_dedup", False)) == bool(enable_dedup)
            and bool(meta.get("dedup_on_pair", False)) == bool(dedup_on_pair)
            and bool(meta.get("enable_punct_noise_filter", False)) == bool(enable_punct_noise_filter)
            and int(meta.get("punct_run_threshold", -1)) == int(punct_run_threshold)
        ):
            vocab = VietnameseVocab()
            vocab.word2idx = {k: int(v) for k, v in payload["word2idx"].items()}
            vocab.idx2word = {int(v): k for k, v in vocab.word2idx.items()}
            status_cb(f"Loaded vocab cache: {cache_path.name} ({len(vocab)} tokens)")
            return vocab

    status_cb("Building vocabulary from train split. This may take a while...")
    split_expr = f"train[:{train_samples}]"
    train_ds = load_dataset(dataset_name, split=split_expr)

    counter: Counter[str] = Counter()
    total = len(train_ds)
    kept = 0
    remove_reasons: Counter[str] = Counter()
    dedup_seen: set[str] = set()
    for idx, sample in enumerate(train_ds, start=1):
        article = sample.get("article", "")
        abstract = sample.get("abstract", "")
        if article is None or abstract is None or not str(article).strip() or not str(abstract).strip():
            remove_reasons["empty"] += 1
            continue

        article_norm = normalize_for_filter(article)
        abstract_norm = normalize_for_filter(abstract)
        src_tokens_raw = article_norm.split()
        tgt_tokens_raw = abstract_norm.split()
        src_len = len(src_tokens_raw)
        tgt_len = len(tgt_tokens_raw)

        if src_len < min_article_tokens:
            remove_reasons["src_too_short"] += 1
            continue
        if src_len > max_article_tokens:
            remove_reasons["src_too_long"] += 1
            continue
        if tgt_len < min_abstract_tokens:
            remove_reasons["tgt_too_short"] += 1
            continue
        if tgt_len > max_abstract_tokens:
            remove_reasons["tgt_too_long"] += 1
            continue

        compression = tgt_len / max(src_len, 1)
        if compression < min_compression_ratio:
            remove_reasons["compression_too_small"] += 1
            continue
        if compression > max_compression_ratio:
            remove_reasons["compression_too_large"] += 1
            continue

        if enable_punct_noise_filter and (
            has_noisy_punctuation_pattern(article_norm, punct_run_threshold)
            or has_noisy_punctuation_pattern(abstract_norm, punct_run_threshold)
        ):
            remove_reasons["noisy_punct_pattern"] += 1
            continue

        if noise_char_ratio(article_norm) > max_noise_char_ratio or noise_char_ratio(abstract_norm) > max_noise_char_ratio:
            remove_reasons["noise_too_high"] += 1
            continue

        if unique_token_ratio(src_tokens_raw) < min_article_unique_ratio:
            remove_reasons["src_low_unique_ratio"] += 1
            continue
        if unique_token_ratio(tgt_tokens_raw) < min_abstract_unique_ratio:
            remove_reasons["tgt_low_unique_ratio"] += 1
            continue

        if enable_dedup:
            dedup_key = f"{article_norm} || {abstract_norm}" if dedup_on_pair else article_norm
            if dedup_key in dedup_seen:
                remove_reasons["duplicate"] += 1
                continue
            dedup_seen.add(dedup_key)

        counter.update(tokenize_vi(article))
        counter.update(tokenize_vi(abstract))
        kept += 1

        if idx % 500 == 0 or idx == total:
            status_cb(f"Vocab build progress: {idx}/{total}")

    sorted_items = sorted(counter.items(), key=lambda x: (-x[1], x[0]))
    vocab = VietnameseVocab()
    for token, freq in sorted_items:
        if freq < min_freq:
            continue
        if len(vocab) >= max_vocab_size:
            break
        vocab.add_token(token)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "cache_version": VOCAB_CACHE_VERSION,
            "dataset_name": dataset_name,
            "train_samples": train_samples,
            "min_freq": min_freq,
            "max_vocab_size": max_vocab_size,
            "min_article_tokens": min_article_tokens,
            "max_article_tokens": max_article_tokens,
            "min_abstract_tokens": min_abstract_tokens,
            "max_abstract_tokens": max_abstract_tokens,
            "min_compression_ratio": min_compression_ratio,
            "max_compression_ratio": max_compression_ratio,
            "max_noise_char_ratio": max_noise_char_ratio,
            "min_article_unique_ratio": min_article_unique_ratio,
            "min_abstract_unique_ratio": min_abstract_unique_ratio,
            "enable_dedup": enable_dedup,
            "dedup_on_pair": dedup_on_pair,
            "enable_punct_noise_filter": enable_punct_noise_filter,
            "punct_run_threshold": punct_run_threshold,
            "kept_samples": kept,
            "total_samples": total,
        },
        "word2idx": vocab.word2idx,
    }
    cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    if remove_reasons:
        top = ", ".join(f"{k}={v}" for k, v in remove_reasons.most_common(5))
        status_cb(f"Advanced filter kept {kept}/{total}. Top removed: {top}")
    status_cb(f"Built vocabulary: {len(vocab)} tokens. Cached to {cache_path.name}")
    return vocab


class Encoder(nn.Module):
    def __init__(self, input_dim: int, emb_dim: int, enc_hid_dim: int, dec_hid_dim: int, dropout: float) -> None:
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim, padding_idx=PAD_IDX)
        self.rnn = nn.LSTM(emb_dim, enc_hid_dim, batch_first=True, bidirectional=True)
        self.fc_hidden = nn.Linear(enc_hid_dim * 2, dec_hid_dim)
        self.fc_cell = nn.Linear(enc_hid_dim * 2, dec_hid_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src: torch.Tensor):
        embedded = self.dropout(self.embedding(src))
        encoder_outputs, (hidden, cell) = self.rnn(embedded)

        hidden_cat = torch.cat((hidden[-2], hidden[-1]), dim=1)
        cell_cat = torch.cat((cell[-2], cell[-1]), dim=1)

        hidden = torch.tanh(self.fc_hidden(hidden_cat))
        cell = torch.tanh(self.fc_cell(cell_cat))
        return encoder_outputs, hidden, cell


class BahdanauAttention(nn.Module):
    def __init__(self, enc_hid_dim: int, dec_hid_dim: int) -> None:
        super().__init__()
        self.attn = nn.Linear(enc_hid_dim * 2 + dec_hid_dim, dec_hid_dim)
        self.v = nn.Linear(dec_hid_dim, 1, bias=False)

    def forward(self, hidden: torch.Tensor, encoder_outputs: torch.Tensor) -> torch.Tensor:
        src_len = encoder_outputs.shape[1]
        hidden_rep = hidden.unsqueeze(1).repeat(1, src_len, 1)
        energy = torch.tanh(self.attn(torch.cat((hidden_rep, encoder_outputs), dim=2)))
        attention = self.v(energy).squeeze(2)
        return torch.softmax(attention, dim=1)


class Decoder(nn.Module):
    def __init__(
        self,
        output_dim: int,
        emb_dim: int,
        enc_hid_dim: int,
        dec_hid_dim: int,
        dropout: float,
        attention: BahdanauAttention,
    ) -> None:
        super().__init__()
        self.output_dim = output_dim
        self.attention = attention
        self.embedding = nn.Embedding(output_dim, emb_dim, padding_idx=PAD_IDX)
        self.rnn = nn.LSTM(emb_dim + enc_hid_dim * 2, dec_hid_dim, batch_first=True)
        self.fc_out = nn.Linear(dec_hid_dim + enc_hid_dim * 2 + emb_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        input_tokens: torch.Tensor,
        hidden: torch.Tensor,
        cell: torch.Tensor,
        encoder_outputs: torch.Tensor,
    ):
        input_tokens = input_tokens.unsqueeze(1)
        embedded = self.dropout(self.embedding(input_tokens))

        attn_weights = self.attention(hidden, encoder_outputs).unsqueeze(1)
        context = torch.bmm(attn_weights, encoder_outputs)

        rnn_input = torch.cat((embedded, context), dim=2)
        output, (hidden, cell) = self.rnn(rnn_input, (hidden.unsqueeze(0), cell.unsqueeze(0)))

        output = output.squeeze(1)
        context = context.squeeze(1)
        embedded = embedded.squeeze(1)

        logits = self.fc_out(torch.cat((output, context, embedded), dim=1))
        return logits, hidden.squeeze(0), cell.squeeze(0)


class Seq2Seq(nn.Module):
    def __init__(self, encoder: Encoder, decoder: Decoder, device: torch.device) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device


@dataclass
class InferenceConfig:
    dataset_name: str = DEFAULT_DATASET_NAME
    train_samples_for_vocab: int = DEFAULT_TRAIN_SAMPLES_FOR_VOCAB
    min_freq: int = DEFAULT_MIN_FREQ
    max_vocab_size: int = DEFAULT_MAX_VOCAB_SIZE
    min_article_tokens: int = DEFAULT_MIN_ARTICLE_TOKENS
    max_article_tokens: int = DEFAULT_MAX_ARTICLE_TOKENS
    min_abstract_tokens: int = DEFAULT_MIN_ABSTRACT_TOKENS
    max_abstract_tokens: int = DEFAULT_MAX_ABSTRACT_TOKENS
    min_compression_ratio: float = DEFAULT_MIN_COMPRESSION_RATIO
    max_compression_ratio: float = DEFAULT_MAX_COMPRESSION_RATIO
    max_noise_char_ratio: float = DEFAULT_MAX_NOISE_CHAR_RATIO
    min_article_unique_ratio: float = DEFAULT_MIN_ARTICLE_UNIQUE_RATIO
    min_abstract_unique_ratio: float = DEFAULT_MIN_ABSTRACT_UNIQUE_RATIO
    enable_dedup: bool = DEFAULT_ENABLE_DEDUP
    dedup_on_pair: bool = DEFAULT_DEDUP_ON_PAIR
    enable_punct_noise_filter: bool = DEFAULT_ENABLE_PUNCT_NOISE_FILTER
    punct_run_threshold: int = DEFAULT_PUNCT_RUN_THRESHOLD
    max_src_len: int = DEFAULT_MAX_SRC_LEN
    max_tgt_len: int = DEFAULT_MAX_TGT_LEN
    min_tgt_len: int = DEFAULT_MIN_TGT_LEN
    no_repeat_ngram_size: int = DEFAULT_NO_REPEAT_NGRAM_SIZE
    decode_top_k: int = DEFAULT_DECODE_TOP_K
    max_token_repeats: int = DEFAULT_MAX_TOKEN_REPEATS
    decode_num_beams: int = DEFAULT_DECODE_NUM_BEAMS
    decode_length_penalty: float = DEFAULT_DECODE_LENGTH_PENALTY
    decode_comma_penalty: float = DEFAULT_DECODE_COMMA_PENALTY
    decode_block_consecutive_punct: bool = DEFAULT_DECODE_BLOCK_CONSECUTIVE_PUNCT
    postprocess_reduce_comma: bool = DEFAULT_POSTPROCESS_REDUCE_COMMA
    postprocess_max_comma_ratio: float = DEFAULT_POSTPROCESS_MAX_COMMA_RATIO
    emb_dim: int = DEFAULT_EMB_DIM
    enc_hid_dim: int = DEFAULT_ENC_HID_DIM
    dec_hid_dim: int = DEFAULT_DEC_HID_DIM
    enc_dropout: float = DEFAULT_ENC_DROPOUT
    dec_dropout: float = DEFAULT_DEC_DROPOUT
    no_repeat_punct: bool = DEFAULT_NO_REPEAT_PUNCT


class LSTMSummarizerEngine:
    def __init__(self, cfg: InferenceConfig, status_cb) -> None:
        self.cfg = cfg
        self.status_cb = status_cb
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.vocab: VietnameseVocab | None = None
        self.model: Seq2Seq | None = None
        self.comma_idx: int | None = None

    def _status(self, msg: str) -> None:
        self.status_cb(msg)

    def load(self, checkpoint_path: Path) -> str:
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        self._status("Loading checkpoint...")
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        if not isinstance(state_dict, dict):
            raise RuntimeError("Checkpoint format is invalid. Expected state_dict dictionary.")

        ckpt_vocab_size = int(state_dict["encoder.embedding.weight"].shape[0])
        emb_dim = int(state_dict["encoder.embedding.weight"].shape[1])
        enc_hid_dim = int(state_dict["encoder.rnn.weight_ih_l0"].shape[0] // 4)
        dec_hid_dim = int(state_dict["decoder.rnn.weight_ih_l0"].shape[0] // 4)

        def _build_vocab(
            cache_tag: str,
            *,
            legacy: bool,
            min_freq_override: int | None = None,
            max_vocab_override: int | None = None,
        ) -> VietnameseVocab:
            use_min_freq = int(self.cfg.min_freq if min_freq_override is None else min_freq_override)
            use_max_vocab = int(self.cfg.max_vocab_size if max_vocab_override is None else max_vocab_override)
            cache_name = (
                f"lstm_vocab_{cache_tag}_{self.cfg.train_samples_for_vocab}_"
                f"min{use_min_freq}_max{use_max_vocab}.json"
            )
            cache_path = Path("processed_cache") / cache_name
            if legacy:
                return build_or_load_vocab(
                    dataset_name=self.cfg.dataset_name,
                    train_samples=self.cfg.train_samples_for_vocab,
                    min_freq=use_min_freq,
                    max_vocab_size=use_max_vocab,
                    min_article_tokens=0,
                    max_article_tokens=10**9,
                    min_abstract_tokens=0,
                    max_abstract_tokens=10**9,
                    min_compression_ratio=0.0,
                    max_compression_ratio=10.0,
                    max_noise_char_ratio=1.0,
                    min_article_unique_ratio=0.0,
                    min_abstract_unique_ratio=0.0,
                    enable_dedup=False,
                    dedup_on_pair=False,
                    enable_punct_noise_filter=False,
                    punct_run_threshold=999,
                    cache_path=cache_path,
                    status_cb=self._status,
                )

            return build_or_load_vocab(
                dataset_name=self.cfg.dataset_name,
                train_samples=self.cfg.train_samples_for_vocab,
                min_freq=use_min_freq,
                max_vocab_size=use_max_vocab,
                min_article_tokens=self.cfg.min_article_tokens,
                max_article_tokens=self.cfg.max_article_tokens,
                min_abstract_tokens=self.cfg.min_abstract_tokens,
                max_abstract_tokens=self.cfg.max_abstract_tokens,
                min_compression_ratio=self.cfg.min_compression_ratio,
                max_compression_ratio=self.cfg.max_compression_ratio,
                max_noise_char_ratio=self.cfg.max_noise_char_ratio,
                min_article_unique_ratio=self.cfg.min_article_unique_ratio,
                min_abstract_unique_ratio=self.cfg.min_abstract_unique_ratio,
                enable_dedup=self.cfg.enable_dedup,
                dedup_on_pair=self.cfg.dedup_on_pair,
                enable_punct_noise_filter=self.cfg.enable_punct_noise_filter,
                punct_run_threshold=self.cfg.punct_run_threshold,
                cache_path=cache_path,
                status_cb=self._status,
            )

        # Try advanced-filter vocab first (matches latest notebook training pipeline).
        vocab = _build_vocab(f"v{VOCAB_CACHE_VERSION}", legacy=False)

        # Fallback for older checkpoints trained without advanced filtering.
        if len(vocab) != ckpt_vocab_size:
            self._status(
                "Vocab mismatch with advanced filter cache. "
                f"Trying legacy vocab build... (vocab={len(vocab)}, ckpt={ckpt_vocab_size})"
            )
            legacy_vocab = _build_vocab("legacy_v1", legacy=True)
            if len(legacy_vocab) == ckpt_vocab_size:
                vocab = legacy_vocab
            else:
                self._status(
                    "Legacy vocab still mismatched. "
                    f"Trying auto min_freq search... (legacy={len(legacy_vocab)}, ckpt={ckpt_vocab_size})"
                )
                auto_vocab = None
                for auto_min_freq in (2, 1):
                    candidate = _build_vocab(
                        f"legacy_auto_mf{auto_min_freq}",
                        legacy=True,
                        min_freq_override=auto_min_freq,
                    )
                    if len(candidate) == ckpt_vocab_size:
                        auto_vocab = candidate
                        self._status(f"Matched checkpoint vocab with auto min_freq={auto_min_freq}.")
                        break

                if auto_vocab is not None:
                    vocab = auto_vocab
                else:
                    raise RuntimeError(
                        "Vocab size mismatch with checkpoint after advanced, legacy, and auto-search rebuild. "
                        f"advanced={len(vocab)}, legacy={len(legacy_vocab)}, checkpoint={ckpt_vocab_size}. "
                        "Please verify checkpoint/data config."
                    )

        self.vocab = vocab
        self.comma_idx = vocab.word2idx.get(",", None)

        attention = BahdanauAttention(enc_hid_dim=enc_hid_dim, dec_hid_dim=dec_hid_dim)
        encoder = Encoder(
            input_dim=len(vocab),
            emb_dim=emb_dim,
            enc_hid_dim=enc_hid_dim,
            dec_hid_dim=dec_hid_dim,
            dropout=self.cfg.enc_dropout,
        )
        decoder = Decoder(
            output_dim=len(vocab),
            emb_dim=emb_dim,
            enc_hid_dim=enc_hid_dim,
            dec_hid_dim=dec_hid_dim,
            dropout=self.cfg.dec_dropout,
            attention=attention,
        )

        model = Seq2Seq(encoder=encoder, decoder=decoder, device=self.device).to(self.device)
        model.load_state_dict(state_dict)
        model.eval()
        self.model = model

        return f"Loaded checkpoint on {self.device.type.upper()} | vocab={len(vocab)}"

    def _encode_source(self, text: str) -> list[int]:
        assert self.vocab is not None
        src_tokens = tokenize_vi(text)
        src_ids = [self.vocab.stoi(tok) for tok in src_tokens][: self.cfg.max_src_len - 1]
        src_ids.append(EOS_IDX)
        return src_ids

    def _decode_ids(self, ids: list[int]) -> str:
        assert self.vocab is not None
        words = [self.vocab.itos(tid) for tid in ids if tid not in {PAD_IDX, SOS_IDX, EOS_IDX, UNK_IDX}]
        words = self._postprocess_prediction_tokens(words)
        text = " ".join(words)
        text = text.replace("_", " ")
        text = re.sub(r"\s+([,.;:!?])", r"\1", text)
        text = re.sub(r"([,.;:!?]){2,}", r"\1", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def _is_punctuation_token(self, token: str) -> bool:
        return bool(re.fullmatch(r"[,.!?;:]+", token)) or token == "..."

    def _is_punctuation_token_id(self, token_id: int) -> bool:
        assert self.vocab is not None
        return self._is_punctuation_token(self.vocab.itos(token_id))

    def _postprocess_prediction_tokens(self, tokens: list[str]) -> list[str]:
        if not tokens:
            return tokens

        cleaned: list[str] = []
        prev_is_punct = False
        comma_count = 0
        max_commas = max(1, int(len(tokens) * self.cfg.postprocess_max_comma_ratio))

        for i, tok in enumerate(tokens):
            is_punct = self._is_punctuation_token(tok)

            if self.cfg.decode_block_consecutive_punct and is_punct and prev_is_punct:
                continue

            # Remove noisy pair like ", ." or ".,"
            if tok == "," and i + 1 < len(tokens) and tokens[i + 1] == ".":
                continue

            if self.cfg.postprocess_reduce_comma and tok == ",":
                if comma_count >= max_commas:
                    continue
                comma_count += 1

            cleaned.append(tok)
            prev_is_punct = is_punct

        return cleaned

    def _would_repeat_ngram(self, generated: list[int], candidate: int) -> bool:
        n = self.cfg.no_repeat_ngram_size
        if n <= 1 or len(generated) < n - 1:
            return False

        proposed = generated[-(n - 1) :] + [candidate]
        history = generated + [candidate]
        ngrams = {tuple(history[i : i + n]) for i in range(max(0, len(history) - n))}
        return tuple(proposed) in ngrams

    def _beam_rank_score(self, log_prob: float, seq_len: int) -> float:
        alpha = max(0.0, float(self.cfg.decode_length_penalty))
        length = max(1, seq_len)
        penalty = ((5.0 + length) / 6.0) ** alpha
        return log_prob / penalty

    def _beam_search_ids(self, encoder_outputs: torch.Tensor, hidden: torch.Tensor, cell: torch.Tensor) -> list[int]:
        beam_size = max(1, int(self.cfg.decode_num_beams))
        topk_size = max(int(self.cfg.decode_top_k), beam_size * 2)
        beams: list[tuple[list[int], torch.Tensor, torch.Tensor, float, bool]] = [([], hidden, cell, 0.0, False)]

        for _ in range(self.cfg.max_tgt_len - 1):
            if all(ended for _, _, _, _, ended in beams):
                break

            candidates: list[tuple[list[int], torch.Tensor, torch.Tensor, float, bool]] = []

            for seq, h, c, log_p, ended in beams:
                if ended:
                    candidates.append((seq, h, c, log_p, True))
                    continue

                prev_token = SOS_IDX if not seq else seq[-1]
                input_token = torch.tensor([prev_token], dtype=torch.long, device=self.device)
                logits, next_h, next_c = self.model.decoder(input_token, h, c, encoder_outputs)

                scores = logits.squeeze(0).clone().float()
                scores[PAD_IDX] = -float("inf")
                scores[SOS_IDX] = -float("inf")
                scores[UNK_IDX] = -float("inf")

                if len(seq) < self.cfg.min_tgt_len:
                    scores[EOS_IDX] = -float("inf")

                if self.comma_idx is not None and self.cfg.decode_comma_penalty > 0:
                    scores[self.comma_idx] -= float(self.cfg.decode_comma_penalty)

                if not torch.isfinite(scores).any():
                    candidates.append((seq, next_h, next_c, log_p, True))
                    continue

                log_probs = torch.log_softmax(scores, dim=-1)
                cur_topk = min(topk_size, int(log_probs.shape[0]))
                top_vals, top_ids = torch.topk(log_probs, k=cur_topk)
                token_counts = Counter(seq)

                for lp, tid in zip(top_vals.tolist(), top_ids.tolist()):
                    candidate = int(tid)
                    cand_log_p = log_p + float(lp)

                    if candidate == EOS_IDX:
                        candidates.append((seq, next_h, next_c, cand_log_p, True))
                        continue

                    if self.cfg.decode_block_consecutive_punct and seq:
                        if self._is_punctuation_token_id(seq[-1]) and self._is_punctuation_token_id(candidate):
                            continue

                    if self.cfg.no_repeat_punct and seq and candidate == seq[-1] and self._is_punctuation_token_id(candidate):
                        continue

                    if self.comma_idx is not None and seq and seq[-1] == self.comma_idx and candidate == self.comma_idx:
                        continue

                    if token_counts[candidate] >= self.cfg.max_token_repeats:
                        continue

                    if self._would_repeat_ngram(seq, candidate):
                        continue

                    candidates.append((seq + [candidate], next_h, next_c, cand_log_p, False))

            if not candidates:
                break

            candidates.sort(key=lambda x: self._beam_rank_score(x[3], len(x[0])), reverse=True)
            beams = candidates[:beam_size]

        finished = [beam for beam in beams if beam[4]]
        pool = finished if finished else beams
        best = max(pool, key=lambda x: self._beam_rank_score(x[3], len(x[0])))
        return best[0]

    def summarize(self, text: str) -> str:
        if self.model is None or self.vocab is None:
            raise RuntimeError("Model is not loaded.")

        clean = text.strip()
        if not clean:
            return ""

        src_ids = self._encode_source(clean)
        src_tensor = torch.tensor(src_ids, dtype=torch.long, device=self.device).unsqueeze(0)

        with torch.no_grad():
            encoder_outputs, hidden, cell = self.model.encoder(src_tensor)
            generated = self._beam_search_ids(encoder_outputs, hidden, cell)

        return self._decode_ids(generated)


class LSTMSummaryApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1180x780")
        self.minsize(960, 680)

        self.busy = False
        self.engine: LSTMSummarizerEngine | None = None

        base_dir = Path(__file__).resolve().parent
        default_ckpt = base_dir / "seq2seq_lstm_attention_best.pt"

        self.ckpt_var = tk.StringVar(value=str(default_ckpt))
        self.dataset_var = tk.StringVar(value=DEFAULT_DATASET_NAME)
        self.train_samples_var = tk.IntVar(value=DEFAULT_TRAIN_SAMPLES_FOR_VOCAB)
        self.min_freq_var = tk.IntVar(value=DEFAULT_MIN_FREQ)
        self.max_vocab_var = tk.IntVar(value=DEFAULT_MAX_VOCAB_SIZE)
        self.max_src_len_var = tk.IntVar(value=DEFAULT_MAX_SRC_LEN)
        self.max_tgt_len_var = tk.IntVar(value=DEFAULT_MAX_TGT_LEN)
        self.no_repeat_punct_var = tk.BooleanVar(value=DEFAULT_NO_REPEAT_PUNCT)
        self.status_var = tk.StringVar(value="Ready")

        self._build_ui()

    def _build_ui(self) -> None:
        root = ttk.Frame(self, padding=10)
        root.pack(fill=tk.BOTH, expand=True)

        cfg_frame = ttk.LabelFrame(root, text="Model Config", padding=10)
        cfg_frame.pack(fill=tk.X)

        ttk.Label(cfg_frame, text="Checkpoint").grid(row=0, column=0, sticky=tk.W, padx=(0, 6), pady=4)
        ttk.Entry(cfg_frame, textvariable=self.ckpt_var).grid(row=0, column=1, sticky=tk.EW, pady=4)
        ttk.Button(cfg_frame, text="Browse", command=self._pick_checkpoint).grid(row=0, column=2, padx=(6, 0), pady=4)

        ttk.Label(cfg_frame, text="Dataset").grid(row=1, column=0, sticky=tk.W, padx=(0, 6), pady=4)
        ttk.Entry(cfg_frame, textvariable=self.dataset_var).grid(row=1, column=1, sticky=tk.EW, pady=4)
        ttk.Button(cfg_frame, text="Load Model", command=self._load_model).grid(row=1, column=2, padx=(6, 0), pady=4)

        ttk.Label(cfg_frame, text="train_samples").grid(row=2, column=0, sticky=tk.W, padx=(0, 6), pady=4)
        ttk.Entry(cfg_frame, textvariable=self.train_samples_var, width=12).grid(row=2, column=1, sticky=tk.W, pady=4)

        ttk.Label(cfg_frame, text="min_freq").grid(row=2, column=1, sticky=tk.W, padx=(150, 0), pady=4)
        ttk.Entry(cfg_frame, textvariable=self.min_freq_var, width=8).grid(row=2, column=1, sticky=tk.W, padx=(215, 0), pady=4)

        ttk.Label(cfg_frame, text="max_vocab").grid(row=2, column=1, sticky=tk.W, padx=(310, 0), pady=4)
        ttk.Entry(cfg_frame, textvariable=self.max_vocab_var, width=10).grid(row=2, column=1, sticky=tk.W, padx=(390, 0), pady=4)

        ttk.Label(cfg_frame, text="max_src_len").grid(row=3, column=0, sticky=tk.W, padx=(0, 6), pady=4)
        ttk.Entry(cfg_frame, textvariable=self.max_src_len_var, width=12).grid(row=3, column=1, sticky=tk.W, pady=4)

        ttk.Label(cfg_frame, text="max_tgt_len").grid(row=3, column=1, sticky=tk.W, padx=(150, 0), pady=4)
        ttk.Entry(cfg_frame, textvariable=self.max_tgt_len_var, width=8).grid(row=3, column=1, sticky=tk.W, padx=(215, 0), pady=4)

        ttk.Checkbutton(
            cfg_frame,
            text="No immediate punctuation repetition",
            variable=self.no_repeat_punct_var,
        ).grid(row=3, column=1, sticky=tk.W, padx=(310, 0), pady=4)

        cfg_frame.columnconfigure(1, weight=1)

        text_frame = ttk.Frame(root)
        text_frame.pack(fill=tk.BOTH, expand=True, pady=(10, 0))

        input_frame = ttk.LabelFrame(text_frame, text="Input Article", padding=8)
        input_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))

        self.input_text = tk.Text(input_frame, wrap=tk.WORD, font=("Consolas", 11))
        self.input_text.pack(fill=tk.BOTH, expand=True)

        output_frame = ttk.LabelFrame(text_frame, text="Generated Summary", padding=8)
        output_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(6, 0))

        self.output_text = tk.Text(output_frame, wrap=tk.WORD, font=("Consolas", 11))
        self.output_text.pack(fill=tk.BOTH, expand=True)

        action_frame = ttk.Frame(root)
        action_frame.pack(fill=tk.X, pady=(10, 0))

        ttk.Button(action_frame, text="Summarize", command=self._summarize).pack(side=tk.LEFT)
        ttk.Button(action_frame, text="Clear", command=self._clear_texts).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Label(action_frame, textvariable=self.status_var).pack(side=tk.RIGHT)

    def _pick_checkpoint(self) -> None:
        chosen = filedialog.askopenfilename(
            title="Select checkpoint (.pt)",
            filetypes=[("PyTorch checkpoint", "*.pt"), ("All files", "*.*")],
        )
        if chosen:
            self.ckpt_var.set(chosen)

    def _set_status(self, msg: str) -> None:
        self.after(0, lambda: self.status_var.set(msg))

    def _run_in_thread(self, target, on_error=None, on_done=None) -> None:
        if self.busy:
            return

        self.busy = True

        def runner():
            try:
                target()
            except Exception as exc:  # noqa: BLE001
                err = exc
                if on_error is not None:
                    self.after(0, lambda err=err: on_error(err))
                else:
                    self.after(0, lambda err=err: messagebox.showerror("Error", str(err)))
            finally:
                self.busy = False
                if on_done is not None:
                    self.after(0, on_done)

        threading.Thread(target=runner, daemon=True).start()

    def _build_cfg_from_ui(self) -> InferenceConfig:
        max_tgt_len = int(self.max_tgt_len_var.get())
        dynamic_min_tgt_len = max(DEFAULT_MIN_TGT_LEN, int(max_tgt_len * 0.35))
        return InferenceConfig(
            dataset_name=self.dataset_var.get().strip(),
            train_samples_for_vocab=int(self.train_samples_var.get()),
            min_freq=int(self.min_freq_var.get()),
            max_vocab_size=int(self.max_vocab_var.get()),
            max_src_len=int(self.max_src_len_var.get()),
            max_tgt_len=max_tgt_len,
            min_tgt_len=dynamic_min_tgt_len,
            emb_dim=DEFAULT_EMB_DIM,
            enc_hid_dim=DEFAULT_ENC_HID_DIM,
            dec_hid_dim=DEFAULT_DEC_HID_DIM,
            enc_dropout=DEFAULT_ENC_DROPOUT,
            dec_dropout=DEFAULT_DEC_DROPOUT,
            no_repeat_punct=bool(self.no_repeat_punct_var.get()),
        )

    def _load_model(self) -> None:
        checkpoint = Path(self.ckpt_var.get().strip())
        cfg = self._build_cfg_from_ui()

        def job():
            self._set_status("Loading model...")
            engine = LSTMSummarizerEngine(cfg=cfg, status_cb=self._set_status)
            message = engine.load(checkpoint)
            self.engine = engine
            self._set_status(message)

        def on_error(exc: Exception):
            self.status_var.set("Load failed")
            messagebox.showerror("Load Model Error", str(exc))

        self._run_in_thread(job, on_error=on_error)

    def _summarize(self) -> None:
        if self.engine is None:
            messagebox.showwarning("Model not loaded", "Please load model first.")
            return

        article = self.input_text.get("1.0", tk.END).strip()
        if not article:
            messagebox.showwarning("Empty input", "Please enter article text.")
            return

        def job():
            self._set_status("Summarizing...")
            summary = self.engine.summarize(article)
            self.after(0, lambda: self._set_output(summary))
            self._set_status("Done")

        def on_error(exc: Exception):
            self.status_var.set("Summarization failed")
            messagebox.showerror("Summarization Error", str(exc))

        self._run_in_thread(job, on_error=on_error)

    def _set_output(self, text: str) -> None:
        self.output_text.delete("1.0", tk.END)
        self.output_text.insert(tk.END, text)

    def _clear_texts(self) -> None:
        self.input_text.delete("1.0", tk.END)
        self.output_text.delete("1.0", tk.END)
        self.status_var.set("Ready")


def main() -> None:
    random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    app = LSTMSummaryApp()
    app.mainloop()


if __name__ == "__main__":
    main()
