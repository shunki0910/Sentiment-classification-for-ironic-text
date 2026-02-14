from datasets import load_dataset

# TweetEval irony タスクをロード
dataset = load_dataset("cardiffnlp/tweet_eval", "irony")

# 保存先ディレクトリ
output_dir = "./tweeteval_irony_parquet"

# parquet 形式で保存
dataset["train"].to_parquet(f"{output_dir}/irony_train.parquet")
dataset["validation"].to_parquet(f"{output_dir}/irony_validation.parquet")
dataset["test"].to_parquet(f"{output_dir}/irony_test.parquet")

print("Download & save completed.")
