import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import ByteLevelBPETokenizer
from model import GreyMatter

config = {
        'vocab_size': 25000,
        'seq_len': 1024,
        'd_model': 768,
        'n_heads': 8,
        'n_layers': 12,
        'd_ff': 4 * 768,
        'max_seq_len': 1024,
        'dropout': 0.1,
        'batch_size': 8,
        'grad_acc_step': 8, # effective_batch_size = batch_size * grad_acc_step
        'learning_rate': 1e-4,
        'weight_decay': 0.01,
        'num_epochs': 3,
        'train_split': 0.8,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    }

vocab_path = os.path.join("tokenizer", "vocab.json")
merges_path = os.path.join("tokenizer", "merges.txt")
if not os.path.isfile(vocab_path) or not os.path.isfile(merges_path):
    raise FileNotFoundError(f"Tokenizer files not found at {vocab_path} and {merges_path}")

# Load the trained BPE tokenizer
tokenizer = ByteLevelBPETokenizer(vocab_path, merges_path)
print("Tokenizer loaded")

print("Tokenizer vocab size:", tokenizer.get_vocab_size())

model = GreyMatter(
    d_model=config["d_model"],
    n_heads=config["n_heads"],
    vocab_size=config["vocab_size"],
    n_layers=config["n_layers"],
    d_ff=config["d_ff"],
    max_seq_len=config["max_seq_len"],
    dropout=config["dropout"]
)
device = config["device"]
# download from https://huggingface.co/johnsonarokiadoss52197/greymatter-123M/resolve/main/greymatter-123m-sft.pt
checkpoint = torch.load("greymatter-123m-sft.pt", map_location="cpu")
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print("Model loaded")

print("Model parameters:", model.get_parameter_count())
model = model.to(device)

def generate_text(prompt, max_length=config["max_seq_len"], temperature=1.0):
    """Generate text given a prompt"""
    
    # Tokenize prompt
    encoded = tokenizer.encode(prompt)
    input_ids = torch.tensor([encoded.ids], dtype=torch.long).to(device)
    
    generated = input_ids.clone()
    
    with torch.no_grad():
        for _ in range(max_length):
            outputs = model(generated)
            next_token_logits = outputs[0, -1, :] / temperature
            
            # Sample next token
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, 1)
            
            generated = torch.cat([generated, next_token.unsqueeze(0)], dim=1)
            
            # Stop if EOS token
            if next_token.item() == tokenizer.token_to_id("[EOS]"):
                break
            print(tokenizer.decode([next_token.item()]), end="")
    generated_text = tokenizer.decode(generated[0].tolist())
    return generated_text

prompt = "Once upon a time,"
generated_text = generate_text(prompt, max_length=100, temperature=1.0)
# print(generated_text)