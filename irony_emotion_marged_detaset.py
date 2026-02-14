print("Checkpoint_0")
import pandas as pd
from datasets import load_dataset, Dataset
print("Checkpoint_1")
SPLITS = ["train", "validation", "test"]

for split in SPLITS:
    print(f"\nProcessing {split} split...")

    # =========================
    # 1. irony → emotion
    # =========================
    irony_ds = load_dataset(
        "parquet",
        data_files={split: f"./irony_test_with_emotion_dora/irony_{split}_with_emotion_dora.parquet"},
    )[split]

    irony_df = irony_ds.to_pandas()

    # label → irony_label
    irony_df = irony_df.rename(columns={
        "label": "irony_label"
    })

    # irony由来なので emotion_label は存在するが OK
    # 列順を統一
    irony_df = irony_df[["text", "irony_label", "emotion_label"]]

    # =========================
    # 2. emotion → irony
    # =========================
    emotion_ds = load_dataset(
        "parquet",
        data_files={split: f"emotion_{split}_with_irony.parquet"},
    )[split]

    emotion_df = emotion_ds.to_pandas()

    # label → emotion_label
    emotion_df = emotion_df.rename(columns={
        "label": "emotion_label"
    })

    # emotion由来なので irony_label は存在するが OK
    emotion_df = emotion_df[["text", "irony_label", "emotion_label"]]

    # =========================
    # 3. 縦結合（重要）
    # =========================
    merged_df = pd.concat(
        [irony_df, emotion_df],
        axis=0,
        ignore_index=True
    )

    # =========================
    # 4. 保存
    # =========================
    parquet_path = f"tweeteval_{split}_irony_emotion_union.parquet"
    csv_path = f"tweeteval_{split}_irony_emotion_union.csv"

    Dataset.from_pandas(merged_df).to_parquet(parquet_path)
    merged_df.to_csv(csv_path, index=False)

    print(f"Saved: {parquet_path}")
    print(f"Saved: {csv_path}")

print("\nAll splits merged by UNION successfully.")

print("Checkpoint_2")