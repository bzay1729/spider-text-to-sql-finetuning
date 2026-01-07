# Spider Text to SQL Finetuning
Schema-aware text-to-SQL fine-tuning on the Spider benchmark using LLaMA, Unsloth, PEFT, and LoRA.

# Spider Text-to-SQL Fine-Tuning (Unsloth + LoRA)

Fine-tuning a lightweight LLaMA-based instruction model for **Text-to-SQL** on the **Spider** benchmark using **Unsloth** (4-bit) + **LoRA** adapters.

## Project Overview
This project trains a text-to-SQL model that converts natural language questions into SQL queries using the Spider dataset. The pipeline:
- Builds a **schema string** per database from Spider `tables.json`
- Converts Spider JSON format into an **instruction-style JSONL** dataset
- Fine-tunes a 4-bit instruction model with **LoRA adapters** using Unsloth
- Saves the trained model + tokenizer
- Runs a quick **sanity-check inference** on sample questions

## Dataset (Spider)
Spider includes multiple databases and examples across train/dev/test splits. The slide deck used during the project summarizes the split sizes (Train/Dev/Test).  
**Note:** dataset files are not included in this repo and must be downloaded separately. :contentReference[oaicite:5]{index=5}

Official Spider page: https://yale-lily.github.io/spider :contentReference[oaicite:6]{index=6}

## Prompt Format
Each training example is constructed as:

### Question:
<natural language question>
### Database ID:
<db_id>
### Schema:
Tables: table1(colA, colB, ...), table2(colX, colY, ...)

Target output is the **gold SQL query**.

This schema-aware prompt design matches the “fine-tuning with schema relation” approach described in the project materials. :contentReference[oaicite:7]{index=7}

## Model + Fine-Tuning
Current training script uses:
- Base model: `unsloth/Llama-3.2-1B-Instruct-bnb-4bit`
- LoRA adapters (r=16, alpha=16, dropout=0.05)
- Unsloth for memory-efficient fine-tuning

LoRA + Unsloth are used to reduce GPU memory needs and speed up training. :contentReference[oaicite:8]{index=8}

## Repository Contents
- `text_tosql_finetunned.py` — end-to-end pipeline (data prep → fine-tuning → saving → inference)

## Setup
Recommended environment: **Google Colab GPU** (script currently includes Colab + Drive paths).

Install dependencies (as used in the script):
- `unsloth`, `trl`, `transformers`, `datasets`, `peft`, `bitsandbytes`, `accelerate`

## Running (Colab-style)
1. Place Spider files in Google Drive (or adjust paths):
   - `train_spider.json`, `dev.json`, `test.json`
   - `tables.json`, and test schema tables file
2. Run `text_tosql_finetunned.py` to:
   - Build schema dictionaries
   - Convert datasets to JSONL
   - Fine-tune with Unsloth + LoRA
   - Save model + tokenizer
   - Run sanity-check inference

## Evaluation Notes
Spider commonly uses:
- **Exact Match**: predicted SQL exactly matches gold SQL
- **Execution Accuracy**: predicted SQL returns the correct result when executed

These are standard metrics referenced in the project material. :contentReference[oaicite:9]{index=9}

## Results
Results vary by model size and fine-tuning configuration. The project compares baseline vs fine-tuned vs schema-aware fine-tuning across models.
