# Vietnamese Text Summarization

Dự án gồm hai nhánh tóm tắt văn bản tiếng Việt:

1. `build_pytorch`: tự xây mô hình Seq2Seq LSTM + Bahdanau Attention bằng PyTorch.
2. `finetuning`: fine-tune mô hình Seq2Seq/Transformer và hỗ trợ app Tkinter, ONNX Runtime.

## Cấu trúc chính

| Đường dẫn | Vai trò |
| --- | --- |
| `build_pytorch/summary_training.ipynb` | Notebook huấn luyện, đánh giá mô hình LSTM + Attention |
| `build_pytorch/summary_lstm_tkinter_app.py` | App Tkinter dùng checkpoint LSTM |
| `build_pytorch/summary_lstm_shared_config.py` | Đồng bộ cấu hình giữa notebook LSTM và app |
| `build_pytorch/summary_lstm_shared_config.json` | Cấu hình hiện tại của app LSTM |
| `build_pytorch/DOCS_SUMMARY_TRAINING.md` | Tài liệu kỹ thuật đầy đủ cho nhánh LSTM |
| `build_pytorch/BAO_CAO_DO_AN_TOM_TAT_LSTM.md` | Báo cáo đồ án cho nhánh LSTM |
| `train_summary.py` | Script train nhánh fine-tuning |
| `finetuning/summary_finetuning.ipynb` | Notebook fine-tuning |
| `finetuning/summary_tkinter_app.py` | App Tkinter cho model fine-tuned |
| `finetuning/export_onnx_model.py` | Export model fine-tuned sang ONNX |
| `finetuning/BAO_CAO_TRAINING.md` | Báo cáo nhánh fine-tuning |

## Nhánh PyTorch LSTM

Notebook chính:

```text
build_pytorch/summary_training.ipynb
```

Mô hình:

- Encoder-Decoder Seq2Seq.
- Encoder dùng Bidirectional LSTM.
- Decoder dùng LSTM.
- Bahdanau Attention.
- Vocabulary word-level với Underthesea word tokenization.

Cấu hình hiện tại:

| Tham số | Giá trị |
| --- | ---: |
| Train / Validation / Test samples | 40000 / 5000 / 5000 |
| Sau lọc | 32854 / 3729 / 3706 |
| `max_src_len` / `max_tgt_len` | 256 / 64 |
| `min_freq` / `max_vocab_size` | 5 / 40000 |
| `emb_dim` / `enc_hid_dim` / `dec_hid_dim` | 256 / 384 / 384 |
| Checkpoint | `build_pytorch/seq2seq_lstm_attention_best.pt` |

Kết quả đánh giá hiện tại trên 500 mẫu test:

| Metric | Giá trị |
| --- | ---: |
| ROUGE-1 | 40.4830 |
| ROUGE-2 | 12.1886 |
| ROUGE-L | 27.2206 |
| TokenF1 | 0.2256 |
| Token Accuracy | 0.0330 |

Tài liệu chi tiết:

```text
build_pytorch/DOCS_SUMMARY_TRAINING.md
build_pytorch/BAO_CAO_DO_AN_TOM_TAT_LSTM.md
```

## Chạy app LSTM

Từ thư mục gốc repo:

```bash
./venv/bin/python build_pytorch/summary_lstm_tkinter_app.py
```

Chức năng app:

- Chọn checkpoint `.pt`.
- Load hoặc build vocabulary cache.
- Nhập hoặc mở file `.txt`.
- Sinh summary bằng beam search.
- Xuất summary.
- Xem thông tin model và lịch sử chạy trong tab `Run Metrics`.

Phím tắt:

| Phím | Chức năng |
| --- | --- |
| `Ctrl+O` | Mở file input |
| `Ctrl+S` | Xuất summary |
| `Ctrl+Enter` | Tóm tắt |
| `F5` | Refresh metrics |

## Nhánh fine-tuning

Train/evaluate:

```bash
./venv/bin/python train_summary.py
```

Chạy app:

```bash
./venv/bin/python finetuning/summary_tkinter_app.py
```

Export ONNX:

```bash
./venv/bin/python finetuning/export_onnx_model.py \
  --input_dir ./vit5-vietnews-summary/best \
  --output_dir ./vit5-vietnews-summary/best-onnx
```

## Ghi chú môi trường

Nhánh fine-tuning dùng dependencies trong `requirements.txt`.

Nhánh LSTM trong `build_pytorch` cần thêm các gói notebook/app như:

```bash
./venv/bin/pip install datasets underthesea rouge-score scikit-learn seaborn pandas matplotlib
```

Notebook `summary_training.ipynb` cũng có cell tự cài/cập nhật các gói cần thiết.
