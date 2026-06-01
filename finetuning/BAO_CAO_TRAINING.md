# Bao Cao Du An Training/Fine-tuning Tom Tat Van Ban Tieng Viet

## 1. Tong quan du an

Du an nay fine-tune mo hinh seq2seq `VietAI/vit5-base` cho bai toan tom tat van ban tieng Viet. Mo hinh nhan dau vao la noi dung bai bao va sinh ra ban tom tat ngan, dua tren dataset VietNews da duoc dua len Hugging Face Hub.

Thanh phan training hien co gom hai luong chinh:

- `summary_finetuning.ipynb`: notebook dung de train/fine-tune theo tung buoc, phu hop chay tren Colab hoac moi truong GPU.
- `train_summary.py` va thu muc `src/summarization/`: pipeline da tach module, phu hop chay lai bang script va de bao tri lau dai.

San pham dau ra cua qua trinh training la thu muc model Hugging Face co the load bang app Tkinter hien tai, hoac export sang ONNX de chay voi `ONNX Runtime`.

## 2. Muc tieu bai toan

Bai toan duoc mo hinh hoa theo dang sequence-to-sequence:

- Input: mot bai bao tieng Viet trong cot `article`.
- Output: ban tom tat tham chieu trong cot `abstract`.
- Prompt/prefix: `tom tat: ` trong code thuc te la `tóm tắt: `.
- Mo hinh nen hoc cach nen thong tin quan trong, giu noi dung chinh, va sinh van ban ngan hon bai goc.

Vi su dung ho T5, prefix nhiem vu duoc them vao dau input de mo hinh nhan dien tac vu:

```text
tóm tắt: <noi dung bai bao>
```

## 3. Dataset

Dataset dang dung:

```text
vohuutridung/yuhthe-ws-vietnews
```

Dataset co cac split:

- `train`
- `validation`
- `test`

Theo notebook `summary_finetuning.ipynb`, profile da chay gan nhat dung:

| Split | So mau |
| --- | ---: |
| Train | 1000 |
| Validation | 500 |
| Test | 100 |

Theo cau hinh script hien tai trong `src/summarization/config.py`, mac dinh dung:

| Split | So mau |
| --- | ---: |
| Train | 8000 |
| Validation | 800 |
| Test | 200 |

Neu dat cac bien `train_samples`, `val_samples`, `test_samples` thanh `None`, pipeline se dung toan bo split tu Hugging Face Dataset.

## 4. Mo hinh nen

Mo hinh nen:

```text
VietAI/vit5-base
```

Dac diem:

- Kien truc: T5/Seq2Seq encoder-decoder.
- Ngon ngu: tieng Viet.
- Nhiem vu fine-tune: abstractive summarization.
- So tham so ghi nhan trong notebook: `225,950,976`.

Tokenizer duoc load bang `AutoTokenizer.from_pretrained(..., use_fast=False)` de on dinh hon voi SentencePiece-based tokenizer. Code co fallback sang `T5Tokenizer` va tai `spiece.model` neu gap loi metadata tokenizer.

## 5. Cau truc code training

### Entry point

`train_summary.py` la script chay toan bo pipeline:

1. Khoi tao `TrainingConfig`.
2. Set seed.
3. Load tokenizer, model, data collator.
4. Load va tokenize dataset.
5. Tao metrics va trainer.
6. Train.
7. Evaluate tren test set.
8. Luu best model va tokenizer.
9. Chay thu mot sample inference.

Lenh chay:

```bash
./venv/bin/python train_summary.py
```

### Module cau hinh

File:

```text
src/summarization/config.py
```

Chua class `TrainingConfig`, gom model, dataset, sample size, token length, hyperparameter, output path va seed.

### Module data

File:

```text
src/summarization/data.py
```

Chuc nang:

- Load dataset tu Hugging Face bang `load_dataset`.
- Chia thanh `train`, `validation`, `test`.
- Loc dong loi/rong bang `_is_valid_sample`.
- Them prefix `tóm tắt: ` vao `article`.
- Tokenize input theo `max_source_length`.
- Tokenize label theo `max_target_length`.
- Gan `labels` cho Seq2SeqTrainer.

### Module modeling

File:

```text
src/summarization/modeling.py
```

Chuc nang:

- Build tokenizer.
- Build model `AutoModelForSeq2SeqLM`.
- Bat `gradient_checkpointing_enable()` de giam VRAM.
- Set `model.config.use_cache = False` de tuong thich gradient checkpointing.
- Tao `DataCollatorForSeq2Seq` voi dynamic padding.
- Neu co CUDA, pad sequence theo boi so 8 de toi uu Tensor Core.
- Tu dong chon `fp16` hoac `bf16` dua tren kha nang GPU.

### Module training

File:

```text
src/summarization/training.py
```

Chuc nang:

- Tao `Seq2SeqTrainingArguments`.
- Dung scheduler `cosine`.
- Dung optimizer `adamw_torch`.
- Bat `predict_with_generate=True` de evaluation sinh summary that.
- Evaluate va save theo epoch.
- Load best model at end.
- Chon best model theo `rougeL` trong script module.
- Gan `EarlyStoppingCallback(early_stopping_patience=2)`.
- Tuong thich ca ten tham so cu/moi cua Transformers: `evaluation_strategy` va `eval_strategy`.

### Module metrics

File:

```text
src/summarization/metrics.py
```

Metrics:

- ROUGE-1
- ROUGE-2
- ROUGE-L
- `gen_len`

Ket qua ROUGE duoc nhan 100 de hien thi dang phan tram.

Module nay cung xu ly cac truong hop:

- Prediction tra ve tuple.
- Prediction dang logits 3D thi lay `argmax`.
- Label co `-100` thi thay bang `pad_token_id` de decode.
- Prediction/label rong thi thay bang `<empty>` de metric khong crash.

### Module inference

File:

```text
src/summarization/inference.py
```

Ham `summarize_text` dung de sinh summary mot bai bao, voi cac tham so:

- `max_new_tokens`
- `num_beams`
- `no_repeat_ngram_size=3`
- `length_penalty=1.0`

## 6. Cau hinh fine-tuning hien tai

Cau hinh script hien tai:

| Tham so | Gia tri |
| --- | --- |
| `model_name` | `VietAI/vit5-base` |
| `dataset_name` | `vohuutridung/yuhthe-ws-vietnews` |
| `train_samples` | `8000` |
| `val_samples` | `800` |
| `test_samples` | `200` |
| `max_source_length` | `256` |
| `max_target_length` | `64` |
| `task_prefix` | `tóm tắt: ` |
| `learning_rate` | `3e-5` |
| `weight_decay` | `0.01` |
| `train_batch_size` | `4` |
| `eval_batch_size` | `4` |
| `grad_accum_steps` | `2` |
| `num_train_epochs` | `5` |
| `warmup_steps` | `300` |
| `num_beams` | `4` |
| `output_dir` | `./vit5-vietnews-summary` |
| `best_model_dir` | `./vit5-vietnews-summary/best` |
| `logging_steps` | `50` |
| `save_total_limit` | `2` |
| `dataloader_num_workers` | `2` |
| `seed` | `42` |

Cau hinh notebook da chay gan nhat:

| Tham so | Gia tri |
| --- | --- |
| `train_samples` | `1000` |
| `val_samples` | `500` |
| `test_samples` | `100` |
| `grad_accum_steps` | `4` |
| `num_train_epochs` | `1` |
| `warmup_steps` | `500` |
| `output_dir` | `./vit5-vietnews-summary/full-train` |
| `best_model_dir` | `./vit5-vietnews-summary/full-train/best` |
| `eval_steps` | `500` |
| `save_steps` | `500` |
| `save_total_limit` | `3` |
| `dataloader_num_workers` | `4` |
| `resume_if_possible` | `True` |
| `metric_for_best_model` | `eval_loss` |
| `greater_is_better` | `False` |
| `save_safetensors` | `False` |

## 7. Thiet lap toi uu tai nguyen

Pipeline hien tai co cac toi uu sau:

- `gradient_checkpointing_enable()` de giam bo nho khi backpropagation.
- `use_cache=False` de tranh xung dot voi gradient checkpointing.
- Mixed precision tu dong:
  - Neu GPU ho tro BF16 thi dung `bf16=True`.
  - Neu khong ho tro BF16 nhung co CUDA thi dung `fp16=True`.
  - Neu CPU thi tat ca mixed precision deu tat.
- Dynamic padding bang `DataCollatorForSeq2Seq`.
- `pad_to_multiple_of=8` khi co CUDA.
- `gradient_accumulation_steps` de mo phong effective batch size lon hon.

Theo notebook, moi truong chay gan nhat:

```text
Device: cuda
use_fp16=False
use_bf16=True
```

## 8. Ket qua training ghi nhan trong notebook

Notebook `summary_finetuning.ipynb` da resume tu:

```text
vit5-vietnews-summary/full-train/checkpoint-13
```

Ket qua validation tai step 63:

| Metric | Gia tri |
| --- | ---: |
| Training Loss | `17.767083` |
| Validation Loss | `3.273555` |
| ROUGE-1 | `46.9720` |
| ROUGE-2 | `16.0146` |
| ROUGE-L | `30.5958` |
| ROUGE-Lsum | `30.5675` |
| Gen Len | `63.0000` |

Ket qua test in ra trong notebook:

| Metric | Gia tri |
| --- | ---: |
| ROUGE-1 | `46.97%` |
| ROUGE-2 | `16.01%` |
| ROUGE-L | `30.60%` |
| ROUGE-Lsum | `30.57%` |
| GEN LEN | `63.00` |

Thong so train runtime trong notebook:

| Metric | Gia tri |
| --- | ---: |
| Global step | `63` |
| Epoch | `1.0` |
| Train runtime | `361.6468s` |
| Train samples/second | `2.765` |
| Train steps/second | `0.174` |
| Train loss | `13.3084` |

## 9. Danh gia chat luong hien tai

Mac du ROUGE trong notebook khong qua thap, sample inference va phan debug prediction cho thay output co nhieu ky tu la:

```text
*_nghĩa+giả này,
*_+___Z_[_]_!_...
```

Nhan xet ky thuat:

- Mo hinh da sinh duoc chuoi khong rong, nhung chat luong ngon ngu chua on dinh.
- Output co dau hieu tokenizer/model artifact chua khop hoac training chua hoi tu.
- Notebook chi train profile gan nhat voi `1000` mau va `1` epoch, chua du de ket luan mo hinh da tot.
- `GEN LEN = 63` gan sat `max_target_length=64`, co the mo hinh dang co xu huong sinh den tran do dai.
- Can kiem tra lai tokenizer save/load, dac biet voi artifact co `tokenizer_class=TokenizersBackend`.

## 10. Artifact da sinh ra

Thu muc artifact hien co:

```text
vit5-vietnews-summary/best
vit5-vietnews-summary/full-train/best
vit5-vietnews-summary/best-onnx
vit5-vietnews-summary/checkpoint-63
vit5-vietnews-summary/checkpoint-3000
vit5-vietnews-summary/full-train/checkpoint-13
vit5-vietnews-summary/full-train/checkpoint-63
```

Y nghia:

- `vit5-vietnews-summary/best`: model best theo script/output hien tai, dung duoc voi app Tkinter backend PyTorch.
- `vit5-vietnews-summary/full-train/best`: model luu tu notebook full-train profile.
- `vit5-vietnews-summary/best-onnx`: model da export sang ONNX, dung voi backend `ONNX Runtime`.
- `checkpoint-*`: checkpoint trung gian de resume training.

## 11. Cach tai lap training

### Cai dat moi truong

```bash
./venv/bin/pip install -r requirements.txt
```

Neu chua co virtual environment:

```bash
python3 -m venv venv
./venv/bin/pip install -U pip
./venv/bin/pip install -r requirements.txt
```

### Chay script training

```bash
./venv/bin/python train_summary.py
```

Sau khi chay xong, model duoc luu vao:

```text
./vit5-vietnews-summary/best
```

### Chay notebook

Mo:

```text
summary_finetuning.ipynb
```

Chay tu tren xuong duoi:

1. Import va khai bao pipeline.
2. Cau hinh train.
3. Load/tokenize dataset.
4. Load model/trainer.
5. Train/evaluate.
6. Debug prediction.
7. Luu model va test inference.

## 12. Cach dung model sau training

Model sau training co the load bang app Tkinter:

```bash
./venv/bin/python summary_tkinter_app.py
```

Trong app:

1. Chon `Model dir` tro den thu muc model da train.
2. Chon `Backend = PyTorch`.
3. Bam `Load model`.
4. Dan van ban vao `Input article`.
5. Bam `Tóm tắt`.

Neu can ONNX:

```bash
./venv/bin/python export_onnx_model.py \
  --input_dir ./vit5-vietnews-summary/best \
  --output_dir ./vit5-vietnews-summary/best-onnx
```

Sau do trong app chon:

```text
Backend = ONNX Runtime
Model dir = ./vit5-vietnews-summary/best-onnx
```

## 13. Rủi ro va van de can theo doi

### Chat luong output

Output hien tai trong notebook con nhieu ky tu bat thuong. Can danh gia lai bang tap test lon hon va doc thu nhieu mau inference thuc te.

### Tokenizer artifact

Mot so artifact local co tokenizer metadata khong chuan, vi du `tokenizer_class=TokenizersBackend`. App Tkinter da co logic load truc tiep `tokenizer.json`, nhung training pipeline nen duoc kiem tra de dam bao tokenizer luu ra co the tai lai on dinh bang Transformers.

### Thoi luong training

Profile notebook gan nhat chi train `1` epoch tren `1000` mau. De co model dung that, nen train voi nhieu mau hon va it nhat vai epoch, sau do so sanh bang validation/test.

### Metric va early stopping

Notebook co canh bao:

```text
early stopping required metric_for_best_model, but did not find eval_loss so early stopping is disabled
```

Can dong bo ten metric giua `metric_for_best_model` va metric trainer tra ve. Script module hien tai chon `rougeL`, con notebook profile chon `eval_loss`.

## 14. De xuat cai thien tiep theo

Huong uu tien:

1. Dong bo notebook va module `src/summarization` de tranh hai cau hinh khac nhau.
2. Train lai voi dataset lon hon: bat dau `8000/800/200`, sau do tang len full split neu GPU cho phep.
3. Luu tokenizer bang format chuan va test load lai ngay sau khi save.
4. Them script inference CLI rieng de test batch nhieu bai bao ngoai app Tkinter.
5. Ghi lai bang so sanh theo run: config, checkpoint, ROUGE, sample output, thoi gian train.
6. Neu output van loi ky tu, kiem tra lai pairing tokenizer/model va cach decode label/prediction.

## 15. Ket luan

Du an da co day du nen tang cho fine-tuning tom tat tieng Viet bang ViT5:

- Co dataset, model base, pipeline tokenize, trainer, metric va inference.
- Code da tach module de de bao tri.
- Notebook co the chay tung buoc tren GPU/Colab.
- Model da duoc luu thanh artifact local va co duong export ONNX.
- App Tkinter co the load model sau training de suy luan desktop.

Trang thai hien tai phu hop de tiep tuc cai thien chat luong model. Viec quan trong nhat tiep theo la train lai co he thong hon, dong bo cau hinh, theo doi sample output sau moi run va sua triet de van de tokenizer/artifact neu con xuat hien.
