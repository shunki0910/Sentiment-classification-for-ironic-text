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
matplotlib.use("Agg")  # ★ GUIなし環境用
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
# 3. dataset
# =========================
dataset = load_dataset(
    "parquet",
    data_files={
        "train": "emotion_train.parquet",
        "validation": "emotion_validation.parquet",
        "test": "emotion_test.parquet",
    },
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH)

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
# 5. DoRA via PEFT
# =========================
peft_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=8,
    lora_alpha=16,
    lora_dropout=0.10,
    bias="none",

    # ★ DoRA を有効化 ★
    use_dora=True,

    # MLP のみ（ inject_dora_mlp と一致）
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
    output_dir="./llama3_emotion_dora_peft",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=3e-5,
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
trainer.evaluate(eval_dataset=dataset["validation"])

trainer.train()

# =========================
# 7. test & save
# =========================
#print(trainer.evaluate(dataset["test"]))

trainer.save_model("./llama3_emotion_dora_peft")
tokenizer.save_pretrained("./llama3_emotion_dora_peft")

print("Checkpoint_5")
 



print("train_loss:", lc_callback.train_loss)
print("eval_loss:", lc_callback.eval_loss)
print("eval_f1:", lc_callback.eval_f1)





os.makedirs("plots_emotion_epock:5", exist_ok=True)


plt.figure(figsize=(8, 6))

# ---- Train loss ----
plt.plot(
    lc_callback.train_steps,
    lc_callback.train_loss,
    label="Train Loss",
    color="tab:blue",      
    alpha=0.7,
)

# ---- Eval loss ----
plt.plot(
    lc_callback.eval_steps,
    lc_callback.eval_loss,
    label="Validetion Loss",
    color="tab:orange",    
    linewidth=2,
)

plt.xlabel("Training Step")
plt.ylabel("Loss")
plt.title("Training & Validation Loss")
plt.legend()
plt.grid(True)

plt.savefig("plots_emotion_epock:5/train_eval_loss.png")
plt.close()


# ---- Eval Macro-F1 ----
plt.figure()
plt.plot(lc_callback.eval_epochs, lc_callback.eval_f1)
plt.xlabel("Epoch")
plt.ylabel("Macro F1")
plt.title("Validation Macro-F1")
plt.grid(True)
plt.savefig("plots_emotion_epock:5/eval_macro_f1.png")
plt.close()


print("Checkpoint_6")