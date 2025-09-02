import os
import glob
import pandas as pd

# download parquet files from https://huggingface.co/datasets/tiiuae/falcon-refinedweb/tree/main/data (downloaded 0 to 12 for greymatter-pretraining)
def process_parquet_to_txt(parquet_files, output_path):
    if os.path.exists(output_path):
        print(f"{output_path} already exists, skipping...")
        return
    with open(output_path, 'w', encoding='utf-8') as f:
        for file in parquet_files:
            df = pd.read_parquet(file)
            for content in df['content']:
                # Basic quality filters
                if len(content) < 50:  # Too short
                    continue
                if len(content) > 100_000:  # Too long
                    continue
                
                # Write with document separator
                f.write(content.strip() + '\n<|endoftext|>\n')

parquet_files = glob.glob("*.parquet")
process_parquet_to_txt(parquet_files, output_path="fineweb_subset.txt")

from tokenizers import ByteLevelBPETokenizer
import os 
# 1. Initialize
tokenizer = ByteLevelBPETokenizer()

# 2. Train on your extracted text
tokenizer.train(
    files=["fineweb_subset.txt"],
    vocab_size=25000,
    min_frequency=2,
    special_tokens=[
        "<s>", "<pad>", "</s>", "<unk>", "<mask>", "<|endoftext|>"
    ],
)

# 3. Save to disk (creates vocab.json & merges.txt)
os.makedirs("tokenizer", exist_ok=True)
tokenizer.save_model("tokenizer")
tokenizer.save_model("tokenizer")
print("Tokenizer files written to tokenizer/")

def prepare_train_val_split(data_path="output.txt", train_percent=0.9):
    # train.txt, val.txt exists skip
    path = os.path.dirname(data_path)
    train_path = os.path.join(path, "train.txt")
    val_path = os.path.join(path, "val.txt")
    if not os.path.exists(train_path) and not os.path.exists(val_path):
        with open(data_path, "r", encoding="utf-8") as file:
            lines = file.readlines()
        
        split_idx = int(len(lines) * train_percent)
        train_lines = "\n".join(lines[:split_idx])
        val_lines = "\n".join(lines[split_idx:])
        
        with open(train_path, "w") as file:
            file.write(train_lines)
            
        with open(val_path, "w") as file:
            file.write(val_lines)
        print("Train Validation split complete")
    else:
        print("Train and Validation files exists, skipping split")
    return train_path, val_path

prepare_train_val_split(data_path="fineweb_subset.txt")