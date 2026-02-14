# =========================
# 0. imports
# =========================
print("Checkpoint_0")
import torch
import numpy as np
import pandas as pd

print("Checkpoint_1")

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    TrainerCallback,
)

print("Checkpoint_2")
from peft import LoraConfig, get_peft_model, TaskType

print("Checkpoint_3")
from sklearn.metrics import f1_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

print("Checkpoint_4")

# =========================
# 1. metrics
# =========================
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"macro_f1": f1_score(labels, preds, average="macro")}

# =========================
# 2. config
# =========================
MODEL_NAME = "meta-llama/Meta-Llama-3-8B-Instruct"
NUM_LABELS = 4
MAX_LENGTH = 128
SEED = 42

torch.manual_seed(SEED)

# =========================
# 3. dataset（union）
# =========================
dataset = load_dataset(
    "parquet",
    data_files={
        "train": "tweeteval_train_irony_emotion_union.parquet",
        "validation": "tweeteval_validation_irony_emotion_union.parquet",
        "test": "tweeteval_test_irony_emotion_union.parquet",
    },
)

# emotion_label がある行だけ使う
def filter_emotion(example):
    return example["emotion_label"] is not None

dataset = dataset.filter(filter_emotion)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

# =========================
# 4. 条件付き入力を作る
# =========================
def build_conditional_text(example):
    irony = example["irony_label"]
    prefix = (
        "The following text is ironic.\nText: "
        if irony == 1
        else "The following text is not ironic.\nText: "
    )
    example["input_text"] = prefix + example["text"]
    return example

dataset = dataset.map(build_conditional_text)

def tokenize(batch):
    return tokenizer(
        batch["input_text"],
        truncation=True,
        max_length=MAX_LENGTH,
    )

dataset = dataset.map(tokenize, batched=True)
dataset = dataset.remove_columns(
    ["text", "input_text", "irony_label"]
)
dataset = dataset.rename_column("emotion_label", "labels")
dataset.set_format("torch")

# =========================
# 5. model
# =========================
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
model.config.pad_token_id = tokenizer.pad_token_id

# =========================
# 6. DoRA
# =========================
peft_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=8,
    lora_alpha=16,
    lora_dropout=0.15,
    bias="none",
    use_dora=True,
    target_modules=["up_proj", "down_proj", "gate_proj"],
)

model = get_peft_model(model, peft_config)

for name, param in model.named_parameters():
    if "classifier" in name:
        param.requires_grad = True

model.print_trainable_parameters()

# =========================
# 7. training
# =========================

class LearningCurveCallback(TrainerCallback):
    def __init__(self):
        self.train_loss = []
        self.train_steps = []

        self.eval_loss = []
        self.eval_f1 = []
        self.eval_epochs = []
        self.eval_steps = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        if "loss" in logs:
            self.train_loss.append(logs["loss"])
            self.train_steps.append(state.global_step)

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics is None:
            return

        if "eval_loss" not in metrics:
            return
        

        epoch = state.epoch
        if epoch is None:
            epoch = 0

        self.eval_epochs.append(state.epoch)
        self.eval_steps.append(state.global_step)

        if "eval_loss" in metrics:
            self.eval_loss.append(metrics["eval_loss"])

        if "eval_macro_f1" in metrics:
            self.eval_f1.append(metrics["eval_macro_f1"])

lc_callback = LearningCurveCallback()

training_args = TrainingArguments(
    output_dir="./llama3_irony_aware_emotion_dora",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=5e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=2,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="macro_f1",
    greater_is_better=True,
    bf16=True,
    logging_steps=50,
    report_to="none",
    seed=SEED,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    tokenizer=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics,
    callbacks=[lc_callback],
)

print("Evaluate before training")
trainer.evaluate()

trainer.train()

trainer.save_model("./llama3_irony_aware_emotion_dora")
tokenizer.save_pretrained("./llama3_irony_aware_emotion_dora")

print("Checkpoint_5")

print("train_loss:", lc_callback.train_loss)
print("eval_loss:", lc_callback.eval_loss)
print("eval_f1:", lc_callback.eval_f1)

# =========================
# 8. plots (learning curves)
# =========================
os.makedirs("plots_emotion_irony", exist_ok=True)

# ---- Loss ----
plt.figure(figsize=(8, 6))
plt.plot(lc_callback.train_steps, lc_callback.train_loss, label="Train Loss")
plt.plot(lc_callback.eval_steps, lc_callback.eval_loss, label="Validation Loss")
plt.xlabel("Step")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.savefig("plots_emotion_irony/loss_curve.png")
plt.close()

# ---- Macro-F1 ----
plt.figure()
plt.plot(lc_callback.eval_steps, lc_callback.eval_f1)
plt.xlabel("Step")
plt.ylabel("Macro F1")
plt.title("Validation Macro-F1")
plt.grid(True)
plt.savefig("plots_emotion_irony/macro_f1_curve.png")
plt.close()

print("Training complete")