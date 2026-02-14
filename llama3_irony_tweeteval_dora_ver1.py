# =========================
# 0. imports
# =========================
print("Checkpoint_0")
import torch
import numpy as np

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
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
)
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
    return {
        "macro_f1": f1_score(labels, preds, average="macro")
    }

# =========================
# 2. config
# =========================
MODEL_NAME = "meta-llama/Meta-Llama-3-8B-Instruct"

NUM_LABELS = 2          # ★ irony は 2値分類
MAX_LENGTH = 128
SEED = 42

torch.manual_seed(SEED)

# =========================
# 3. dataset (TweetEval irony)
# =========================
dataset = load_dataset(
    "parquet",
    data_files={
        "train": "tweeteval_irony_detaset_parquet/irony_train.parquet",
        "validation": "tweeteval_irony_detaset_parquet/irony_validation.parquet",
        "test": "tweeteval_irony_detaset_parquet/irony_test.parquet",
    },
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

import re

def remove_irony_hashtag(text: str) -> str:
    # 大文字小文字を区別せず #irony を除去
    text = re.sub(r"#\s*irony\b", "", text, flags=re.IGNORECASE)
    return text.strip()

def preprocess(batch):
    cleaned_texts = [remove_irony_hashtag(t) for t in batch["text"]]
    return {"text": cleaned_texts}

dataset = dataset.map(preprocess, batched=True)


def tokenize(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        max_length=MAX_LENGTH,
    )

dataset = dataset.map(tokenize, batched=True)
dataset = dataset.remove_columns(["text"])
dataset.set_format("torch")

# =========================
# 4. model
# =========================
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_LABELS,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
model.config.pad_token_id = tokenizer.pad_token_id

# =========================
# 5. DoRA (PEFT)
# =========================
peft_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=8,
    lora_alpha=16,
    lora_dropout=0.15,
    bias="none",

    # ★ DoRA 有効化
    use_dora=True,

    # ★ MLP のみ
    target_modules=[
        "up_proj",
        "down_proj",
        "gate_proj",
    ],
)

model = get_peft_model(model, peft_config)

# classifier は必ず学習
for name, param in model.named_parameters():
    if "classifier" in name:
        param.requires_grad = True

model.print_trainable_parameters()

# =========================
# 6. training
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
        if logs and "loss" in logs:
            self.train_loss.append(logs["loss"])
            self.train_steps.append(state.global_step)

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics is None:
            return

        self.eval_epochs.append(state.epoch)
        self.eval_steps.append(state.global_step)

        if "eval_loss" in metrics:
            self.eval_loss.append(metrics["eval_loss"])

        if "eval_macro_f1" in metrics:
            self.eval_f1.append(metrics["eval_macro_f1"])


lc_callback = LearningCurveCallback()

training_args = TrainingArguments(
    output_dir="./llama3_irony_dora_peft",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=1e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=4,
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

print("Evaluate at epoch 0 (before training)")
trainer.evaluate()

trainer.train()

# =========================
# 7. test & save
# =========================
trainer.save_model("./llama3_irony_dora_peft")
tokenizer.save_pretrained("./llama3_irony_dora_peft")

print("Checkpoint_5")

# =========================
# 8. plots
# =========================
os.makedirs("plots_irony", exist_ok=True)

plt.figure(figsize=(8, 6))
plt.plot(lc_callback.train_steps, lc_callback.train_loss, label="Train Loss")
plt.plot(lc_callback.eval_steps, lc_callback.eval_loss, label="Validation Loss")
plt.xlabel("Step")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.savefig("plots_irony/train_eval_loss.png")
plt.close()

plt.figure()
plt.plot(lc_callback.eval_epochs, lc_callback.eval_f1)
plt.xlabel("Epoch")
plt.ylabel("Macro F1")
plt.title("Validation Macro-F1")
plt.grid(True)
plt.savefig("plots_irony/eval_macro_f1.png")
plt.close()

print("Checkpoint_6")
