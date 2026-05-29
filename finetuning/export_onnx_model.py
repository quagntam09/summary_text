"""Export a fine-tuned Seq2Seq model to ONNX (Optimum ORT format).

Usage:
    ./venv/bin/python export_onnx_model.py \
      --input_dir ./vit5-vietnews-summary/best \
      --output_dir ./vit5-vietnews-summary/best-onnx
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, T5Tokenizer

try:
    from optimum.onnxruntime import ORTModelForSeq2SeqLM
    import onnxruntime as ort
except ModuleNotFoundError as error:
    raise SystemExit(
        "Thiếu backend ONNX cho Optimum. "
        "Hãy cài: pip install \"optimum-onnx[onnxruntime]\""
    ) from error


def load_tokenizer_with_fallback(model_dir: str):
    """Load tokenizer from local model dir with SentencePiece fallback."""
    model_path = Path(model_dir)
    local_spiece = model_path / "spiece.model"
    if local_spiece.exists():
        # Prefer explicit local SentencePiece loading for ViT5/T5 checkpoints.
        # This avoids AutoTokenizer edge-cases with malformed/legacy tokenizer configs.
        return T5Tokenizer(vocab_file=str(local_spiece), legacy=False)

    try:
        return AutoTokenizer.from_pretrained(model_dir, use_fast=False)
    except Exception as err:  # noqa: BLE001
        # Final fallback: local spiece.model if present.
        if local_spiece.exists():
            return T5Tokenizer(vocab_file=str(local_spiece), legacy=False)
        # Try recovering spiece.model from original base model on the Hub.
        candidates: list[str] = []
        config_file = model_path / "config.json"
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
        candidates.append("VietAI/vit5-base")

        for repo_id in candidates:
            try:
                spiece = hf_hub_download(repo_id=repo_id, filename="spiece.model")
                return T5Tokenizer(vocab_file=spiece, legacy=False)
            except Exception:
                continue
        raise RuntimeError(
            "Không load được tokenizer từ local checkpoint. "
            "Hãy kiểm tra thư mục model có file spiece.model."
        ) from err


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Seq2Seq model to ONNX")
    parser.add_argument("--input_dir", required=True, help="Fine-tuned model directory")
    parser.add_argument("--output_dir", required=True, help="Output ONNX directory")
    parser.add_argument(
        "--provider",
        default="CPUExecutionProvider",
        choices=["CPUExecutionProvider", "CUDAExecutionProvider"],
        help="ONNX Runtime provider to validate loading after export.",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy input_dir: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/3] Load tokenizer từ: {input_dir}")
    tokenizer = load_tokenizer_with_fallback(str(input_dir))

    available = ort.get_available_providers()
    selected_provider = args.provider
    if selected_provider not in available:
        if "CPUExecutionProvider" in available:
            print(
                f"[INFO] Provider yêu cầu '{selected_provider}' không khả dụng. "
                "Tự chuyển sang 'CPUExecutionProvider'."
            )
            selected_provider = "CPUExecutionProvider"
        elif available:
            print(
                f"[INFO] Provider yêu cầu '{selected_provider}' không khả dụng. "
                f"Tự chuyển sang '{available[0]}'."
            )
            selected_provider = available[0]
        else:
            raise RuntimeError("Không tìm thấy ONNX Runtime execution provider khả dụng.")

    print("[2/3] Export PyTorch -> ONNX (có thể mất vài phút)...")
    ort_model = ORTModelForSeq2SeqLM.from_pretrained(
        str(input_dir),
        export=True,
        provider=selected_provider,
    )

    print(f"[3/3] Lưu ONNX model vào: {output_dir}")
    ort_model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    print("Export ONNX thành công.")
    print(f"ONNX dir: {output_dir}")


if __name__ == "__main__":
    main()
