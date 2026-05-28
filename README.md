# Vietnamese Text Summarization Fine-tuning

Dự án gồm pipeline huấn luyện mô hình tóm tắt tiếng Việt và app desktop Tkinter để suy luận nhanh.

## Cấu trúc chính

- `train_summary.py`: chạy train/evaluate/save model.
- `summary_tkinter_app.py`: app desktop để load model và tóm tắt văn bản.
- `export_onnx_model.py`: export model Hugging Face sang ONNX.
- `src/summarization/config.py`: cấu hình huấn luyện.
- `src/summarization/data.py`: load + preprocess dataset.
- `src/summarization/modeling.py`: khởi tạo tokenizer/model/collator.
- `src/summarization/metrics.py`: metrics ROUGE.
- `src/summarization/training.py`: tạo training args + trainer.
- `src/summarization/inference.py`: hàm tóm tắt cho inference script.

## 1) Chạy train + evaluate

```bash
./venv/bin/python train_summary.py
```

## 2) Chạy app Tkinter

```bash
./venv/bin/python summary_tkinter_app.py
```

Mặc định app dùng model dir:
- `./vit5-vietnews-summary/best`

## 3) Cách dùng app (từng bước)

1. Chọn `Model dir`.
2. Chọn `Backend` (`PyTorch` hoặc `ONNX Runtime`).
3. Bấm `Load model` và chờ status báo `Loaded ...`.
4. Dán văn bản vào ô `Input article` hoặc bấm `Open .txt`.
5. Chỉnh tham số nếu cần:
- `max_source_length`: độ dài input token tối đa.
- `max_new_tokens`: độ dài summary sinh ra.
- `num_beams`: beam search width.
- `task_prefix`: tiền tố prompt (mặc định `tóm tắt: `).
6. Bấm `Tóm tắt`.
7. Dùng `Copy summary` hoặc `Save summary` để lấy kết quả.

## 4) Phím tắt trong app

- `Ctrl+Enter`: tóm tắt.
- `Ctrl+L`: load model.
- `Ctrl+O`: mở file `.txt`.
- `Ctrl+S`: lưu summary.
- `Ctrl+K`: xóa input/output.

## 5) Dùng backend ONNX Runtime

Nếu chưa cài ONNX backend:

```bash
./venv/bin/pip install "optimum-onnx[onnxruntime]"
```

Export model sang ONNX:

```bash
./venv/bin/python export_onnx_model.py \
  --input_dir ./vit5-vietnews-summary/best \
  --output_dir ./vit5-vietnews-summary/best-onnx
```

Trong app:

1. Chọn `Backend = ONNX Runtime`.
2. Chọn `Model dir = ./vit5-vietnews-summary/best-onnx`.
3. Bấm `Load model`.

Nếu máy không có GPU provider cho ONNX, app tự fallback sang `CPUExecutionProvider`.

## 6) Lỗi thường gặp

- `Model dir không được rỗng / không tìm thấy model dir`: kiểm tra đúng đường dẫn thư mục model.
- `Bạn cần load model trước`: phải load model trước khi bấm tóm tắt.
- `max_source_length / max_new_tokens / num_beams phải > 0`: nhập số nguyên dương.
- Lỗi thiếu ONNX runtime: cài lại `optimum-onnx[onnxruntime]` như hướng dẫn ở trên.

## 7) Chạy theo notebook

Mở `summary_finetuning.ipynb` và chạy tuần tự từ trên xuống nếu muốn kiểm soát từng bước.
