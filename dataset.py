import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tokenizers import ByteLevelBPETokenizer

class TextDataset(Dataset):
    def __init__(self, file_path, tokenizer, seq_len=2048, stride=None, token_bin_path=None):
        self.seq_len = seq_len
        self.tokenizer = tokenizer
        self.stride = stride if stride is not None else seq_len  # default: non-overlapping windows

        # Where to store pre-tokenized ids
        if token_bin_path is None:
            token_bin_path = f"{file_path}.tokens.int32"
        self.token_bin_path = token_bin_path

        # Ensure token bin exists (stream in chunks to keep RAM low)
        if not os.path.isfile(self.token_bin_path):
            self._stream_tokenize_to_bin(file_path)

        # Memory-map the token file (read-only, no RAM blow-up)
        item_size = np.dtype(np.int32).itemsize
        num_bytes = os.path.getsize(self.token_bin_path)
        if num_bytes % item_size != 0:
            raise RuntimeError("Corrupt token bin: size not a multiple of int32")
        self.num_tokens = num_bytes // item_size
        self.tokens = np.memmap(self.token_bin_path, mode='r', dtype=np.int32)

        # Number of training samples (each sample needs seq_len+1 tokens)
        effective = max(0, self.num_tokens - (self.seq_len + 1))
        self.length = 0 if effective <= 0 else (effective // self.stride) + 1

    def _stream_tokenize_to_bin(self, file_path, chunk_chars=8_388_608):
        # Tokenize in chunks, appending int32 ids to a binary file
        with open(file_path, 'r', encoding='utf-8') as fin, open(self.token_bin_path, 'wb') as fout:
            while True:
                chunk = fin.read(chunk_chars)
                if not chunk:
                    break
                ids = self.tokenizer.encode(chunk).ids
                if not ids:
                    continue
                np.asarray(ids, dtype=np.int32).tofile(fout)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        # Compute start position with configured stride
        start = idx * self.stride
        end = start + self.seq_len + 1
        if end > self.num_tokens:
            # Defensive: wrap-around to last valid window
            start = self.num_tokens - (self.seq_len + 1)
            end = self.num_tokens
        window = self.tokens[start:end]
        # Convert to a standalone tensor (copy to detach from memmap)
        tokens_tensor = torch.from_numpy(np.array(window, dtype=np.int64))
        input_ids = tokens_tensor[:-1]
        targets = tokens_tensor[1:]
        return input_ids, targets


def get_dataloader(file_path, seq_len, max_seq_len=None, batch_size=1, stride=None, shuffle=False, num_workers=0, pin_memory=False):
    # Ensure tokenizer files exist
    vocab_path = os.path.join("tokenizer", "vocab.json")
    merges_path = os.path.join("tokenizer", "merges.txt")
    if not os.path.isfile(vocab_path) or not os.path.isfile(merges_path):
        raise FileNotFoundError(f"Tokenizer files not found at {vocab_path} and {merges_path}")

    # Load the trained BPE tokenizer
    tokenizer = ByteLevelBPETokenizer(vocab_path, merges_path)

    # Create dataset and dataloader (memory efficient)
    ds = TextDataset(file_path=file_path, tokenizer=tokenizer, seq_len=seq_len, stride=stride)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=pin_memory)