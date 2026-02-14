# ============================================
# TweetEval irony (train/val/test)
# + Emotion annotation
# ============================================

import torch
import numpy as np
import pandas as pd
import os

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    DataCollatorWithPadding,
)
from peft import PeftModel

# =========================
# 1. config
# =========================
BASE_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
EMOTION_MODEL_DIR = "./llama3_emotion_dora_peft"

MAX_LENGTH = 128
BATCH_SIZE = 16

OUTPUT_DIR = "outputs_irony_with_emotion_ver2"
os.makedirs(OUTPUT_DIR, exist_ok=True)

EMOTION_ID2LABEL = {
    0: "anger",
    1: "joy",
    2: "optimism",
    3: "sadness",
}

# =========================
# 2. load TweetEval irony
# =========================
print("Loading TweetEval irony dataset...")
irony_ds = load_dataset("tweet_eval", "irony")

# =========================
# 3. tokenizer
# =========================
tokenizer = AutoTokenizer.from_pretrained(EMOTION_MODEL_DIR)
tokenizer.pad_token = tokenizer.eos_token

def tokenize(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        max_length=MAX_LENGTH,
    )

# =========================
# 4. model
# =========================
print("Loading emotion classification model...")
base_model = AutoModelForSequenceClassification.from_pretrained(
    BASE_MODEL,
    num_labels=4,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

model = PeftModel.from_pretrained(base_model, EMOTION_MODEL_DIR)
model.eval()

trainer = Trainer(
    model=model,
    tokenizer=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),
)

# =========================
# 5. function: annotate & save
# =========================
def annotate_and_save(split_name: str):
    print(f"\n=== Processing split: {split_name} ===")

    ds = irony_ds[split_name]

    # tokenize
    ds_tok = ds.map(tokenize, batched=True)
    ds_tok.set_format("torch")

    # predict emotion
    preds = trainer.predict(ds_tok)
    logits = preds.predictions
    emotion_ids = np.argmax(logits, axis=-1)
    emotion_names = [EMOTION_ID2LABEL[i] for i in emotion_ids]

    # build dataframe
    df = pd.DataFrame({
        "text": ds["text"],
        "irony_label": ds["label"],
        "emotion_label": emotion_ids,
        "emotion_name": emotion_names,
    })

    # save
    parquet_path = f"{OUTPUT_DIR}/tweeteval_irony_{split_name}_with_emotion.parquet"
    csv_path = f"{OUTPUT_DIR}/tweeteval_irony_{split_name}_with_emotion.csv"

    df.to_parquet(parquet_path, index=False)
    df.to_csv(csv_path, index=False)

    print(f"Saved:")
    print(f"  {parquet_path}")
    print(f"  {csv_path}")

# =========================
# 6. run for each split
# =========================
annotate_and_save("train")
annotate_and_save("validation")
annotate_and_save("test")

print("\nAll splits processed successfully.")
