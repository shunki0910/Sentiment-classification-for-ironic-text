# =========================
# 0. imports
# =========================
print("Checkpoint_0")
import torch
import numpy as np
import re
import os

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    f1_score,
    classification_report,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

print("Checkpoint_1")

# =========================
# 1. config
# =========================
MODEL_DIR = "./llama3_irony_dora_peft"
DATA_DIR = "tweeteval_irony_detaset_parquet"

NUM_LABELS = 2
MAX_LENGTH = 128
SEED = 42

torch.manual_seed(SEED)

# =========================
# 2. dataset (test only)
# =========================
dataset = load_dataset(
    "parquet",
    data_files={
        "test": f"{DATA_DIR}/irony_test.parquet",
    },
)

# =========================
# 3. tokenizer & preprocess
# =========================
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
tokenizer.pad_token = tokenizer.eos_token

def remove_irony_hashtag(text: str) -> str:
    return re.sub(
        r"#\s*irony[\s\W]*",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()

def preprocess(batch):
    cleaned = [remove_irony_hashtag(t) for t in batch["text"]]
    return {"text": cleaned}

dataset = dataset.map(
    preprocess,
    batched=True,
    load_from_cache_file=False,
)

def tokenize(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        max_length=MAX_LENGTH,
    )

dataset = dataset.map(tokenize, batched=True)
dataset = dataset.remove_columns(["text"])
dataset.set_format("torch")

print("Checkpoint_2")

# =========================
# 4. model
# =========================
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
model.config.pad_token_id = tokenizer.pad_token_id
model.eval()

# =========================
# 5. Trainer (inference only)
# =========================
training_args = TrainingArguments(
    output_dir="./tmp_eval",
    per_device_eval_batch_size=16,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    eval_dataset=dataset["test"],
    tokenizer=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),
)

print("Checkpoint_3")

# =========================
# 6. prediction
# =========================
pred_output = trainer.predict(dataset["test"])

logits = pred_output.predictions
labels = pred_output.label_ids
preds = np.argmax(logits, axis=-1)

# =========================
# 7. metrics
# =========================
cm = confusion_matrix(labels, preds)

precision, recall, f1, support = precision_recall_fscore_support(
    labels,
    preds,
    average=None,
    labels=[0, 1],
)

macro_f1 = f1_score(labels, preds, average="macro")

print("\n=== Confusion Matrix ===")
print(cm)

print("\n=== Per-class Metrics ===")
for i in range(NUM_LABELS):
    print(
        f"Class {i} | "
        f"Precision: {precision[i]:.4f} | "
        f"Recall: {recall[i]:.4f} | "
        f"F1: {f1[i]:.4f} | "
        f"Support: {support[i]}"
    )

print(f"\nMacro-F1: {macro_f1:.4f}")

print("\n=== Classification Report ===")
print(
    classification_report(
        labels,
        preds,
        digits=4,
        target_names=["non-irony", "irony"],
    )
)

# =========================
# 8. plot confusion matrix
# =========================
os.makedirs("plots_irony_test", exist_ok=True)

plt.figure(figsize=(6, 5))
plt.imshow(cm, interpolation="nearest")
plt.title("Confusion Matrix (TweetEval Irony)")
plt.colorbar()

tick_marks = np.arange(NUM_LABELS)
plt.xticks(tick_marks, ["non-irony", "irony"])
plt.yticks(tick_marks, ["non-irony", "irony"])

plt.xlabel("Predicted label")
plt.ylabel("True label")

for i in range(NUM_LABELS):
    for j in range(NUM_LABELS):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.tight_layout()
plt.savefig("plots_irony_test/confusion_matrix.png")
plt.close()

print("Checkpoint_4")
print("Test evaluation finished.")
