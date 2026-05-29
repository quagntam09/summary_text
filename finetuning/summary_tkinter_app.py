"""Desktop app for Vietnamese summarization with Tkinter.

Usage:
    ./venv/bin/python summary_tkinter_app.py
"""

from __future__ import annotations

import threading
import time
import tkinter as tk
import warnings
import json
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, PreTrainedTokenizerFast, T5Tokenizer

try:
    import onnxruntime as ort
    from optimum.onnxruntime import ORTModelForSeq2SeqLM
except Exception:  # noqa: BLE001
    ort = None
    ORTModelForSeq2SeqLM = None


APP_TITLE = "Vietnamese Summarization"
DEFAULT_TASK_PREFIX = "tóm tắt: "
DEFAULT_MAX_SOURCE_LENGTH = 256
DEFAULT_MAX_NEW_TOKENS = 64
DEFAULT_NUM_BEAMS = 4


def load_tokenizer(model_dir: str):
    """Load tokenizer with robust fallback order."""
    model_path = Path(model_dir)
    tokenizer_class_name = ""

    if model_path.exists():
        tokenizer_json = model_path / "tokenizer.json"
        config_path = model_path / "tokenizer_config.json"
        config = {}
        if config_path.exists():
            try:
                config = json.loads(config_path.read_text(encoding="utf-8"))
                tokenizer_class_name = str(config.get("tokenizer_class") or "")
            except Exception:  # noqa: BLE001
                config = {}

        if tokenizer_json.exists():
            special_kwargs = {}
            for key in ("unk_token", "pad_token", "eos_token", "bos_token", "sep_token", "cls_token"):
                value = config.get(key)
                if isinstance(value, str):
                    special_kwargs[key] = value
            if isinstance(config.get("additional_special_tokens"), list):
                special_kwargs["additional_special_tokens"] = config["additional_special_tokens"]
            elif isinstance(config.get("extra_special_tokens"), list):
                special_kwargs["additional_special_tokens"] = config["extra_special_tokens"]
            try:
                return PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_json), **special_kwargs)
            except Exception:  # noqa: BLE001
                pass

        if tokenizer_class_name == "T5Tokenizer":
            try:
                return T5Tokenizer.from_pretrained(str(model_path), legacy=False)
            except Exception:  # noqa: BLE001
                pass

    def _load_fast(path_or_repo: str):
        # Local checkpoints may store tokenizer_class=TokenizersBackend.
        # This warning is expected and safe for fast tokenizer loading here.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="The tokenizer class you load from this checkpoint is not the same type.*",
            )
            return PreTrainedTokenizerFast.from_pretrained(path_or_repo)

    if model_path.exists():
        try:
            return _load_fast(str(model_path))
        except Exception:  # noqa: BLE001
            pass

    try:
        return _load_fast(model_dir)
    except Exception:  # noqa: BLE001
        pass

    try:
        return AutoTokenizer.from_pretrained(model_dir, use_fast=False)
    except Exception:  # noqa: BLE001
        spiece = model_path / "spiece.model"
        if spiece.exists():
            return T5Tokenizer(vocab_file=str(spiece), legacy=False)
        raise


class SummarizerEngine:
    def __init__(self) -> None:
        self.backend = "PyTorch"
        self.tokenizer = None
        self.model = None
        self.device = "cpu"

    def load(self, model_dir: str, backend: str) -> str:
        self.backend = backend
        self.tokenizer = load_tokenizer(model_dir)

        if backend == "PyTorch":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_dir)
            self.model.to(self.device)
            self.model.eval()
            return f"Loaded PyTorch on {self.device}"

        if ORTModelForSeq2SeqLM is None or ort is None:
            raise RuntimeError(
                "Thiếu ONNX Runtime/Optimum. Cài: pip install \"optimum-onnx[onnxruntime]\""
            )

        providers = ort.get_available_providers()
        selected = "CUDAExecutionProvider" if "CUDAExecutionProvider" in providers else "CPUExecutionProvider"
        self.model = ORTModelForSeq2SeqLM.from_pretrained(model_dir, provider=selected)
        self.device = selected
        return f"Loaded ONNX with {selected}"

    def summarize(
        self,
        text: str,
        max_source_length: int,
        max_new_tokens: int,
        num_beams: int,
        task_prefix: str,
    ) -> str:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model chưa được load.")

        clean_text = text.strip()
        if not clean_text:
            return ""

        prepared = f"{task_prefix}{clean_text}" if task_prefix else clean_text

        if self.backend == "PyTorch":
            inputs = self.tokenizer(
                prepared,
                return_tensors="pt",
                truncation=True,
                max_length=max_source_length,
            )
            inputs = {
                k: v.to(self.device)
                for k, v in inputs.items()
                if k in {"input_ids", "attention_mask"}
            }

            with torch.no_grad():
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    num_beams=num_beams,
                    no_repeat_ngram_size=3,
                    length_penalty=1.0,
                )
            return self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

        inputs = self.tokenizer(
            prepared,
            return_tensors="pt",
            truncation=True,
            max_length=max_source_length,
        )
        output_ids = self.model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            no_repeat_ngram_size=3,
            length_penalty=1.0,
        )
        return self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()


class SummaryApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1180x780")
        self.minsize(980, 680)

        self.engine = SummarizerEngine()
        self.busy = False

        default_model_dir = Path(__file__).resolve().parent / "vit5-vietnews-summary" / "best"
        self.model_dir_var = tk.StringVar(value=str(default_model_dir))
        self.backend_var = tk.StringVar(value="PyTorch")
        self.max_source_length_var = tk.IntVar(value=DEFAULT_MAX_SOURCE_LENGTH)
        self.max_new_tokens_var = tk.IntVar(value=DEFAULT_MAX_NEW_TOKENS)
        self.num_beams_var = tk.IntVar(value=DEFAULT_NUM_BEAMS)
        self.task_prefix_var = tk.StringVar(value=DEFAULT_TASK_PREFIX)
        self.status_var = tk.StringVar(value="Ready")
        self.input_stats_var = tk.StringVar(value="0 chars | 0 words")
        self.output_stats_var = tk.StringVar(value="0 chars | 0 words")

        self._build_ui()
        self._bind_shortcuts()

    def _build_ui(self) -> None:
        root = ttk.Frame(self, padding=10)
        root.pack(fill=tk.BOTH, expand=True)

        top = ttk.LabelFrame(root, text="Model", padding=10)
        top.pack(fill=tk.X)

        ttk.Label(top, text="Model dir").grid(row=0, column=0, sticky=tk.W, padx=(0, 8))
        model_entry = ttk.Entry(top, textvariable=self.model_dir_var)
        model_entry.grid(row=0, column=1, sticky=tk.EW, padx=(0, 8))
        ttk.Button(top, text="Browse", command=self._browse_model_dir).grid(row=0, column=2, padx=(0, 8))

        ttk.Label(top, text="Backend").grid(row=0, column=3, sticky=tk.W, padx=(8, 8))
        backend_combo = ttk.Combobox(
            top,
            textvariable=self.backend_var,
            values=["PyTorch", "ONNX Runtime"],
            width=14,
            state="readonly",
        )
        backend_combo.grid(row=0, column=4, padx=(0, 8))

        self.load_btn = ttk.Button(top, text="Load model", command=self._on_load_model)
        self.load_btn.grid(row=0, column=5)
        top.columnconfigure(1, weight=1)

        option = ttk.LabelFrame(root, text="Generation", padding=10)
        option.pack(fill=tk.X, pady=(10, 0))

        ttk.Label(option, text="max_source_length").grid(row=0, column=0, sticky=tk.W, padx=(0, 8))
        ttk.Entry(option, textvariable=self.max_source_length_var, width=8).grid(row=0, column=1, padx=(0, 16))
        ttk.Label(option, text="max_new_tokens").grid(row=0, column=2, sticky=tk.W, padx=(0, 8))
        ttk.Entry(option, textvariable=self.max_new_tokens_var, width=8).grid(row=0, column=3, padx=(0, 16))
        ttk.Label(option, text="num_beams").grid(row=0, column=4, sticky=tk.W, padx=(0, 8))
        ttk.Entry(option, textvariable=self.num_beams_var, width=8).grid(row=0, column=5, padx=(0, 16))
        ttk.Label(option, text="task_prefix").grid(row=0, column=6, sticky=tk.W, padx=(0, 8))
        ttk.Entry(option, textvariable=self.task_prefix_var, width=26).grid(row=0, column=7, sticky=tk.EW)
        option.columnconfigure(7, weight=1)

        body = ttk.Frame(root)
        body.pack(fill=tk.BOTH, expand=True, pady=(10, 0))
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(1, weight=1)

        ttk.Label(body, text="Input article").grid(row=0, column=0, sticky=tk.W, padx=(0, 8))
        ttk.Label(body, text="Summary").grid(row=0, column=1, sticky=tk.W)

        input_frame = ttk.Frame(body)
        input_frame.grid(row=1, column=0, sticky=tk.NSEW, padx=(0, 8))
        input_frame.columnconfigure(0, weight=1)
        input_frame.rowconfigure(0, weight=1)

        self.input_text = tk.Text(input_frame, wrap=tk.WORD, undo=True)
        self.input_text.grid(row=0, column=0, sticky=tk.NSEW)
        input_scroll = ttk.Scrollbar(input_frame, orient=tk.VERTICAL, command=self.input_text.yview)
        input_scroll.grid(row=0, column=1, sticky=tk.NS)
        self.input_text.configure(yscrollcommand=input_scroll.set)

        output_frame = ttk.Frame(body)
        output_frame.grid(row=1, column=1, sticky=tk.NSEW)
        output_frame.columnconfigure(0, weight=1)
        output_frame.rowconfigure(0, weight=1)

        self.output_text = tk.Text(output_frame, wrap=tk.WORD, undo=True)
        self.output_text.grid(row=0, column=0, sticky=tk.NSEW)
        output_scroll = ttk.Scrollbar(output_frame, orient=tk.VERTICAL, command=self.output_text.yview)
        output_scroll.grid(row=0, column=1, sticky=tk.NS)
        self.output_text.configure(yscrollcommand=output_scroll.set)

        ttk.Label(body, textvariable=self.input_stats_var).grid(row=2, column=0, sticky=tk.W, pady=(6, 0))
        ttk.Label(body, textvariable=self.output_stats_var).grid(row=2, column=1, sticky=tk.W, pady=(6, 0))

        btn_row = ttk.Frame(root)
        btn_row.pack(fill=tk.X, pady=(10, 0))

        ttk.Button(btn_row, text="Open .txt", command=self._open_txt).pack(side=tk.LEFT, padx=(0, 8))
        self.sum_btn = ttk.Button(btn_row, text="Tóm tắt", command=self._on_summarize)
        self.sum_btn.pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(btn_row, text="Clear", command=self._clear_all).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(btn_row, text="Copy summary", command=self._copy_summary).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(btn_row, text="Save summary", command=self._save_summary).pack(side=tk.LEFT)

        status = ttk.Label(root, textvariable=self.status_var, anchor=tk.W)
        status.pack(fill=tk.X, pady=(8, 0))

    def _bind_shortcuts(self) -> None:
        self.bind("<Control-Return>", self._on_shortcut_summarize)
        self.bind("<Control-l>", self._on_shortcut_load)
        self.bind("<Control-o>", self._on_shortcut_open)
        self.bind("<Control-s>", self._on_shortcut_save)
        self.bind("<Control-k>", self._on_shortcut_clear)

        self.input_text.bind("<KeyRelease>", self._refresh_input_stats)
        self.output_text.bind("<KeyRelease>", self._refresh_output_stats)

    def _on_shortcut_summarize(self, _event: tk.Event) -> str:
        self._on_summarize()
        return "break"

    def _on_shortcut_load(self, _event: tk.Event) -> str:
        self._on_load_model()
        return "break"

    def _on_shortcut_open(self, _event: tk.Event) -> str:
        self._open_txt()
        return "break"

    def _on_shortcut_save(self, _event: tk.Event) -> str:
        self._save_summary()
        return "break"

    def _on_shortcut_clear(self, _event: tk.Event) -> str:
        self._clear_all()
        return "break"

    def _set_busy(self, state: bool) -> None:
        self.busy = state
        load_state = tk.DISABLED if state else tk.NORMAL
        sum_state = tk.DISABLED if state else tk.NORMAL
        self.load_btn.config(state=load_state)
        self.sum_btn.config(state=sum_state)

    def _safe_positive_int(self, value: int, field_name: str) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError, tk.TclError) as error:
            raise ValueError(f"{field_name} phải là số nguyên.") from error

        if parsed <= 0:
            raise ValueError(f"{field_name} phải > 0.")
        return parsed

    def _text_stats(self, text: str) -> tuple[int, int]:
        clean = text.strip()
        if not clean:
            return 0, 0
        return len(clean), len(clean.split())

    def _refresh_input_stats(self, _event: tk.Event | None = None) -> None:
        chars, words = self._text_stats(self.input_text.get("1.0", tk.END))
        self.input_stats_var.set(f"{chars} chars | {words} words")

    def _refresh_output_stats(self, _event: tk.Event | None = None) -> None:
        chars, words = self._text_stats(self.output_text.get("1.0", tk.END))
        self.output_stats_var.set(f"{chars} chars | {words} words")

    def _browse_model_dir(self) -> None:
        selected = filedialog.askdirectory(initialdir=self.model_dir_var.get() or ".")
        if selected:
            self.model_dir_var.set(selected)

    def _open_txt(self) -> None:
        path = filedialog.askopenfilename(
            title="Open text file",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            content = Path(path).read_text(encoding="utf-8")
        except UnicodeDecodeError:
            content = Path(path).read_text(encoding="utf-8", errors="replace")
        self.input_text.delete("1.0", tk.END)
        self.input_text.insert("1.0", content)
        self._refresh_input_stats()
        self.status_var.set(f"Loaded file: {path}")

    def _copy_summary(self) -> None:
        summary = self.output_text.get("1.0", tk.END).strip()
        if not summary:
            messagebox.showwarning("Warning", "Chưa có summary để copy.")
            return
        self.clipboard_clear()
        self.clipboard_append(summary)
        self.status_var.set("Copied summary to clipboard")

    def _save_summary(self) -> None:
        summary = self.output_text.get("1.0", tk.END).strip()
        if not summary:
            messagebox.showwarning("Warning", "Chưa có summary để lưu.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
            title="Save summary",
        )
        if not path:
            return
        Path(path).write_text(summary + "\n", encoding="utf-8")
        self.status_var.set(f"Saved summary: {path}")

    def _clear_all(self) -> None:
        self.input_text.delete("1.0", tk.END)
        self.output_text.delete("1.0", tk.END)
        self._refresh_input_stats()
        self._refresh_output_stats()
        self.status_var.set("Cleared")

    def _on_load_model(self) -> None:
        if self.busy:
            return
        model_dir = self.model_dir_var.get().strip()
        backend = self.backend_var.get().strip()
        if not model_dir:
            messagebox.showerror("Error", "Model dir không được rỗng.")
            return
        if not Path(model_dir).exists():
            messagebox.showerror("Error", f"Không tìm thấy model dir:\n{model_dir}")
            return

        self._set_busy(True)
        self.status_var.set(f"Loading model ({backend}) ...")

        def worker() -> None:
            start = time.perf_counter()
            try:
                message = self.engine.load(model_dir=model_dir, backend=backend)
            except Exception as error:  # noqa: BLE001
                error_message = str(error)
                self.after(0, lambda m=error_message: self._finish_with_error(m))
                return
            elapsed = time.perf_counter() - start
            self.after(0, lambda: self._finish_load(f"{message} | {elapsed:.2f}s"))

        threading.Thread(target=worker, daemon=True).start()

    def _on_summarize(self) -> None:
        if self.busy:
            return
        if self.engine.model is None:
            messagebox.showwarning("Warning", "Bạn cần load model trước.")
            return

        text = self.input_text.get("1.0", tk.END).strip()
        if not text:
            messagebox.showwarning("Warning", "Input article đang rỗng.")
            return

        try:
            max_source_length = self._safe_positive_int(self.max_source_length_var.get(), "max_source_length")
            max_new_tokens = self._safe_positive_int(self.max_new_tokens_var.get(), "max_new_tokens")
            num_beams = self._safe_positive_int(self.num_beams_var.get(), "num_beams")
        except ValueError as error:
            messagebox.showerror("Error", str(error))
            return

        task_prefix = self.task_prefix_var.get()

        self._set_busy(True)
        self.status_var.set("Summarizing ...")
        self.output_text.delete("1.0", tk.END)

        def worker() -> None:
            start = time.perf_counter()
            try:
                summary = self.engine.summarize(
                    text=text,
                    max_source_length=max_source_length,
                    max_new_tokens=max_new_tokens,
                    num_beams=num_beams,
                    task_prefix=task_prefix,
                )
            except Exception as error:  # noqa: BLE001
                error_message = str(error)
                self.after(0, lambda m=error_message: self._finish_with_error(m))
                return
            elapsed = time.perf_counter() - start
            self.after(0, lambda: self._finish_summary(summary, elapsed))

        threading.Thread(target=worker, daemon=True).start()

    def _finish_load(self, message: str) -> None:
        self._set_busy(False)
        self.status_var.set(message)

    def _finish_summary(self, summary: str, elapsed: float) -> None:
        self._set_busy(False)
        self.output_text.insert("1.0", summary)
        self._refresh_output_stats()
        words = len(summary.split()) if summary.strip() else 0
        self.status_var.set(f"Done | {elapsed:.2f}s | {words} words")

    def _finish_with_error(self, message: str) -> None:
        self._set_busy(False)
        self.status_var.set("Error")
        messagebox.showerror("Error", message)


def main() -> None:
    app = SummaryApp()
    app.mainloop()


if __name__ == "__main__":
    main()
