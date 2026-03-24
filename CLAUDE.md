# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

XLNet Question Answering over SQuAD 2.0. Final project for the Sequential Data Processing course, Master's in AI — UAO 2026-1.

## Commands

```bash
# Activate virtual environment
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Step 1 (run once): Fine-tune xlnet-base-cased on SQuAD 2.0 and save model
python finetune_and_save.py

# Step 2: Run the console demo (requires ./xlnet-qa-finetuned/ to exist)
python xlnet_inference.py

# Step 3: Launch the Streamlit web app
streamlit run app.py
# or
python -m streamlit run app.py
```

## Architecture

The project is structured as a three-layer pipeline:

**1. Fine-tuning (`finetune_and_save.py`)**
- Downloads SQuAD 2.0 JSON files (`squad_train.json`, `squad_dev.json`) if not present
- Loads `xlnet-base-cased` from HuggingFace (`XLNetForQuestionAnsweringSimple`)
- Trains using `SquadDataset` (a `torch.utils.data.Dataset`) with AdamW + linear warmup scheduler
- Saves the best checkpoint (lowest val loss) to `./xlnet-qa-finetuned/`
- Key hyperparameters at the top of the file: `NUM_TRAIN_EXAMPLES=800`, `EPOCHS=2`, `BATCH_SIZE=4`, `MAX_SEQ_LENGTH=256` — increase these with GPU

**2. Inference (`xlnet_inference.py`)**
- `XLNetQA` class loads from `./xlnet-qa-finetuned/` (falls back to `xlnet-base-cased` if missing)
- `XLNetQA.answer(question, context)` → tokenizes with SentencePiece, runs forward pass, masks question tokens from logits, returns `dict` with `answer`, `score`, `start`/`end` char offsets, raw `start_logits`/`end_logits`, `tokens`, and `answerable` bool
- `XLNetQA.get_attention_weights(question, context)` → same forward pass with `output_attentions=True`, returns list of 24 arrays shaped `(num_heads, seq_len, seq_len)`
- `_softmax(x)` is a numerically stable softmax helper used for confidence scoring
- Confidence threshold for "answerable": `score > 0.01`

**3. Streamlit app (`app.py`)**
- Imports `XLNetQA` from `xlnet_inference`
- Displays highlighted answer in context, logit bar charts, and an interactive attention heatmap (selectable layer and head)
- Note: `app.py` is not currently present in the repo — it needs to be created

## Key XLNet details relevant to the code

- **Token format**: `[question] <SEP> [context] <SEP> <CLS>` — `<CLS>` is at the **end** (unlike BERT)
- **Context boundary**: after inference, question tokens are masked (`-inf`) so argmax only selects from context tokens. The boundary is found by locating the first `<SEP>` token ID in `input_ids`
- **Model files in `xlnet-qa-finetuned/`**: `config.json`, `model.safetensors`, `tokenizer_config.json`, `tokenizer.json` — the `spiece.model` SentencePiece file may need to be present for the tokenizer to load correctly
