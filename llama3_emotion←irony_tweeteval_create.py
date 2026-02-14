import torch
import numpy as np
import pandas as pd
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    DataCollatorWithPadding,
)

print("Checkpoint_0")

# =========================
# 1. ironyモデルのロード
# =========================
MODEL_DIR = "./llama3_irony_dora_peft"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_DIR,
    fix_mistral_regex=True
)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR,
    device_map="auto",
    torch_dtype=torch.bfloat16
)
model.config.pad_token_id = tokenizer.pad_token_id

print("Checkpoint_1")

# =========================
# 2. TweetEval emotion データロード
# =========================
dataset = load_dataset("tweet_eval", "emotion")

print(dataset)

# =========================
# 3. Trainer（推論専用）
# =========================
trainer = Trainer(
    model=model,
    tokenizer=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),
)

MAX_LENGTH = 128

# =========================
# 4. splitごとに処理
# =========================
def process_split(split_name):
    print(f"\nProcessing {split_name}...")

    split_dataset = dataset[split_name]

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LENGTH
        )

    tokenized = split_dataset.map(tokenize, batched=True)
    tokenized.set_format(
        type="torch",
        columns=["input_ids", "attention_mask"]
    )

    # ===== 推論 =====
    outputs = trainer.predict(tokenized)
    irony_preds = np.argmax(outputs.predictions, axis=-1)

    # ===== ironyラベル追加 =====
    split_dataset = split_dataset.add_column(
        "irony_label", irony_preds
    )

    # ===== 保存 =====
    parquet_path = f"emotion_{split_name}_with_irony.parquet"
    csv_path = f"emotion_{split_name}_with_irony.csv"

    split_dataset.to_parquet(parquet_path)
    pd.DataFrame(split_dataset).to_csv(csv_path, index=False)

    print(f"Saved: {parquet_path}")
    print(f"Saved: {csv_path}")

# =========================
# 5. 実行
# =========================
for split in ["train", "validation", "test"]:
    process_split(split)

print("\nAll emotion splits processed successfully.")
