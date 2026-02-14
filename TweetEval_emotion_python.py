from datasets import load_dataset

# TweetEval の emotion データセット読み込み
ds = load_dataset("tweet_eval", "emotion")

# 各スプリットを Parquet 形式で保存
ds["train"].to_parquet("emotion_train.parquet")
ds["validation"].to_parquet("emotion_validation.parquet")
ds["test"].to_parquet("emotion_test.parquet")