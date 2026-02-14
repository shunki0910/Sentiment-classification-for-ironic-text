# =========================
# 0. imports
# =========================
print("Eval_Checkpoint_0")

import torch
import numpy as np
import pandas as pd
print("Checkpoint_1")
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
)
print("Checkpoint_2")
from peft import PeftModel

from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    f1_score,
)

print("Checkpoint_3")

print("Eval_Checkpoint_1")

# =========================
# 1. config
# =========================
MODEL_DIR = "./llama3_emotion_dora_peft"
BASE_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"

NUM_LABELS = 4
MAX_LENGTH = 128
SEED = 42

torch.manual_seed(SEED)

# =========================
# 2. dataset (test only)
# =========================
dataset = load_dataset(
    "parquet",
    data_files={
        "test": "tweeteval_test_irony_emotion_union.parquet",
    },
)

# emotion_label が存在する行のみ
dataset = dataset.filter(lambda x: x["emotion_label"] is not None)

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
tokenizer.pad_token = tokenizer.eos_token

# =========================
# 3. 条件付きテキスト（学習時と同一）
# =========================
# def build_conditional_text(example):
#     irony = example["irony_label"]
#     prefix = (
#         "The following text is ironic.\nText: "
#         if irony == 1
#         else "The following text is not ironic.\nText: "
#     )
#     example["input_text"] = prefix + example["text"]
#     return example

# dataset = dataset.map(build_conditional_text)

def tokenize(batch):
    return tokenizer(
        # batch["input_text"],
        batch["text"],
        truncation=True,
        max_length=MAX_LENGTH,
    )

dataset = dataset.map(tokenize, batched=True)

# ★ irony_label は後で使うので残す
dataset = dataset.rename_column("emotion_label", "labels")
dataset.set_format("torch")

test_dataset = dataset["test"]

# =========================
# 4. model
# =========================
base_model = AutoModelForSequenceClassification.from_pretrained(
    BASE_MODEL,
    num_labels=NUM_LABELS,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
base_model.config.pad_token_id = tokenizer.pad_token_id

model = PeftModel.from_pretrained(base_model, MODEL_DIR)
model.eval()

# =========================
# 5. Trainer (predict 用)
# =========================
trainer = Trainer(
    model=model,
    tokenizer=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),
)

# =========================
# 6. prediction
# =========================
print("Running prediction on test set...")
outputs = trainer.predict(test_dataset)

logits = outputs.predictions
y_true = outputs.label_ids
y_pred = np.argmax(logits, axis=-1)

# irony_label を numpy で取得
irony_labels = np.array(test_dataset["irony_label"])

# =========================
# 7. evaluation function
# =========================
def evaluate_subset(y_true, y_pred, title):
    print(f"\n===== {title} =====")

    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix:")
    print(cm)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average=None,
        zero_division=0,
    )

    macro_f1 = f1_score(y_true, y_pred, average="macro")

    for i in range(len(precision)):
        print(
            f"Class {i}: "
            f"Precision={precision[i]:.4f}, "
            f"Recall={recall[i]:.4f}, "
            f"F1={f1[i]:.4f}"
        )

    print(f"Macro-F1: {macro_f1:.4f}")

# =========================
# 8. 全データ評価
# =========================
evaluate_subset(
    y_true,
    y_pred,
    title="ALL TEST DATA"
)

# =========================
# 9. 皮肉文のみ評価
# =========================
mask_irony = irony_labels == 1

evaluate_subset(
    y_true[mask_irony],
    y_pred[mask_irony],
    title="IRONY ONLY (irony_label == 1)"
)

print("\nEvaluation complete.")
