# Build PyTorch - Quick Guide

This folder contains a Tkinter app for Vietnamese news summarization with an LSTM model.

## Required files

- `summary_lstm_tkinter_app.py`: GUI inference app
- `summary_lstm_shared_config.json`: shared runtime config
- `seq2seq_lstm_attention_best.pt`: trained checkpoint
- `requirements.txt`: minimal dependencies for this folder

## Setup

```bash
cd /home/quangtam/projects/summary_text
python -m venv .venv
source .venv/bin/activate
pip install -r build_pytorch/requirements.txt
```

If Tkinter is missing on Ubuntu/Debian:

```bash
sudo apt-get install python3-tk
```

## Run the app

```bash
python build_pytorch/summary_lstm_tkinter_app.py
```

## Configure checkpoint path

Edit `build_pytorch/summary_lstm_shared_config.json` and ensure `checkpoint_path` points to the model file.

Example:

```json
{
  "checkpoint_path": "seq2seq_lstm_attention_best.pt"
}
```

You can also use an absolute path if the model is stored elsewhere.

## Optional: open training notebook

```bash
pip install notebook
jupyter notebook build_pytorch/summary_training.ipynb
```
