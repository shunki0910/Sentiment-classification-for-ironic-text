# =====================================
# test_evaluate_emotion.py
# =====================================

print("Checkpoint_0")

import torch
import numpy as np

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
)

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    f1_score,
)

# =====================================
# 1. config
# =====================================

MODEL_DIR = "./llama3_emotion_dora_peft"   # ★ 学習済みモデル
TEST_FILE = "emotion_test.parquet"

NUM_LABELS = 4
MAX_LENGTH = 128
SEED = 42

torch.manual_seed(SEED)

# =====================================
# 2. load test dataset
# =====================================

print("Loading test dataset")

dataset = load_dataset(
    "parquet",
    data_files={"test": TEST_FILE},
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
tokenizer.pad_token = tokenizer.eos_token

def tokenize(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        max_length=MAX_LENGTH,
    )

dataset = dataset.map(tokenize, batched=True)
dataset = dataset.remove_columns(["text"])
dataset.set_format("torch")

test_dataset = dataset["test"]

# =====================================
# 3. load model
# =====================================

print("Loading trained model")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR,
    num_labels=NUM_LABELS,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

model.config.pad_token_id = tokenizer.pad_token_id
model.eval()

# =====================================
# 4. Trainer (evaluation only)
# =====================================

training_args = TrainingArguments(
    output_dir="./tmp_test_eval",
    per_device_eval_batch_size=16,
    report_to="none",
    bf16=True,
)

trainer = Trainer(
    model=model,
    args=training_args,
    tokenizer=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),
)

# =====================================
# 5. prediction
# =====================================

print("Running prediction on test set")

pred_output = trainer.predict(test_dataset)

logits = pred_output.predictions
labels = pred_output.label_ids
preds = np.argmax(logits, axis=-1)

# =====================================
# 6. evaluation metrics
# =====================================

print("\n=== Confusion Matrix ===")
cm = confusion_matrix(labels, preds)
print(cm)

print("\n=== Classification Report ===")
print(
    classification_report(
        labels,
        preds,
        digits=4,
    )
)

macro_f1 = f1_score(labels, preds, average="macro")
micro_f1 = f1_score(labels, preds, average="micro")
weighted_f1 = f1_score(labels, preds, average="weighted")

print("\n=== F1 Scores ===")
print(f"Macro-F1   : {macro_f1:.4f}")
print(f"Micro-F1   : {micro_f1:.4f}")
print(f"Weighted-F1: {weighted_f1:.4f}")

print("\nCheckpoint_1 (Done)")
