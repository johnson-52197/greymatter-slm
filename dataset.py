import os
import torch
import tiktoken
from torch.utils.data import Dataset, DataLoader
from tokenizers import ByteLevelBPETokenizer

class TextDataset(Dataset):
    def __init__(self, file_path, tokenizer, seq_len=2048):
        self.seq_len = seq_len
        self.tokenizer = tokenizer
        
        # Load entire text
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        # Tokenize into IDs
        tokens = tokenizer.encode(text).ids
        
        # Create sliding windows of length seq_len + 1 (for input + target)
        self.inputs = []
        for i in range(0, len(tokens) - seq_len):  # seq_len ensures we have seq_len+1 tokens
            chunk = tokens[i : i + seq_len + 1]  # +1 for target
            self.inputs.append(torch.tensor(chunk, dtype=torch.long))
    
    def __len__(self):
        return len(self.inputs)
    
    def __getitem__(self, idx):
        tokens = self.inputs[idx]  # Shape: [seq_len + 1]
        input_ids = tokens[:-1]    # Shape: [seq_len]
        targets = tokens[1:]       # Shape: [seq_len]
        return input_ids, targets


def get_dataloader(file_path, seq_len, max_seq_len, batch_size):
    # Ensure tokenizer files exist
    vocab_path = os.path.join("tokenizer", "vocab.json")
    merges_path = os.path.join("tokenizer", "merges.txt")
    if not os.path.isfile(vocab_path) or not os.path.isfile(merges_path):
        raise FileNotFoundError(f"Tokenizer files not found at {vocab_path} and {merges_path}")

    # Load the trained BPE tokenizer
    tokenizer = ByteLevelBPETokenizer(vocab_path, merges_path)

    # Create dataset and dataloader
    ds = TextDataset(file_path=file_path, tokenizer=tokenizer, seq_len=seq_len)
    return DataLoader(ds, batch_size=batch_size, shuffle=True)