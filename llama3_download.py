from huggingface_hub import snapshot_download

# モデルをローカルにダウンロード
model_path = snapshot_download(
    repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
    local_dir="llama3-8b-instruct",  # 保存先フォルダ名（任意）
    token=True                         # huggingface-cli login済みの場合はTrue
)

print("✅ モデルが保存されました:", model_path)
