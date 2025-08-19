import os
import torch
import torch.nn as nn
import torch.optim as optim
import pickle

from dataset import get_dataloader
from model import GreyMatter

# prepare dataset
# data.txt -> train.txt, val.txt
def prepare_train_val_split(data_path="data.txt", train_percent=0.9):
    # train.txt, val.txt exists skip
    path = os.path.dirname(data_path)
    train_path = os.path.join(path, "train.txt")
    val_path = os.path.join(path, "val.txt")
    if not os.path.exists(train_path) and not os.path.exists(val_path):
        with open(data_path, "r", encoding="utf-8") as file:
            text = file.read()
            
        train_data = text[:int(len(text)*train_percent)]
        val_data = text[int(len(text)*train_percent):]
        
        with open(train_path, "w") as file:
            file.write(train_data)
            
        with open(val_path, "w") as file:
            file.write(val_data)
        print("Train Validation split complete")
    else:
        print("Train and Validation files exists, skipping split")
    return train_path, val_path


def train(model, train_loader, val_loader, config, warmup_steps=1000):
    
    device = config["device"]
    model = model.to(device)

    grad_accum_steps = config.get("grad_acc_step", 1)
    
    optimizer = optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config['weight_decay'])
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    total_steps = len(train_loader) // grad_accum_steps * config["num_epochs"]

    # Cosine LR scheduler with warmup
    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    train_losses, val_losses = [], []
    global_step = 0

    for epoch in range(config["num_epochs"]):
        
        model.train()
        epoch_train_loss = 0
        scaled_loss = 0
        optimizer.zero_grad()

        for batch_idx, batch_tokens in enumerate(train_loader):
            input_ids = batch_tokens[0].to(device)
            targets = batch_tokens[1].to(device)
            
            logits = model(input_ids)
            loss = criterion(logits.view(-1, logits.size(-1)), targets.view(-1))
            
            scaled_loss = loss / grad_accum_steps
            scaled_loss.backward()
            
            if (batch_idx + 1) % grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()  # update LR
                optimizer.zero_grad()
                global_step += 1

            epoch_train_loss += loss.item()
            
            if batch_idx % 50 == 0:
                print(f"Epoch {epoch+1}, Step {batch_idx}, Loss: {loss.item():.4f}")

        # validation
        model.eval()
        epoch_val_loss = 0
        
        with torch.no_grad():
            for val_tokens in val_loader:
                input_ids = val_tokens[0].to(device)
                targets = val_tokens[1].to(device)
                logits = model(input_ids)
                loss = criterion(logits.view(-1, logits.size(-1)), targets.view(-1))
                epoch_val_loss += loss.item()
                
        average_train_loss = epoch_train_loss / len(train_loader)
        average_val_loss = epoch_val_loss / len(val_loader)
        
        train_losses.append(average_train_loss)
        val_losses.append(average_val_loss)
        
        if (epoch + 1) % 2 == 0:
            torch.save(model.state_dict(), f'checkpoint_epoch_{epoch+1}.pt')

    return train_losses, val_losses
    

config = {
    'vocab_size': 5000,
    'seq_length': 256,
    'd_model': 128,
    'n_heads': 8,
    'n_layers': 4,
    'd_ff': 4 * 128,
    'max_seq_len': 512,
    'dropout': 0.1,
    'batch_size': 1,
    'grad_acc_step': 32, # effective_batch_size = batch_size * grad_acc_step
    'learning_rate': 1e-4,
    'weight_decay': 0.01,
    'num_epochs': 1,
    'train_split': 0.9,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
}

    model = GreyMatter(
        d_model=config["d_model"],
        n_heads=config["n_heads"],
        vocab_size=config["vocab_size"],
        n_layers=config["n_layers"],
        d_ff=config["d_ff"],
        max_seq_len=config["max_seq_len"],
        dropout=config["dropout"]
    )

    print(model.get_parameter_count())

    train_path, val_path = prepare_train_val_split(data_path="data.txt", train_percent=config["train_split"])
    
    # prepare data loader
    train_dataloader = get_dataloader(file_path=train_path, seq_len=config["seq_len"], batch_size=config["batch_size"])
    val_dataloader = get_dataloader(file_path=val_path, seq_len=config["seq_len"], batch_size=config["batch_size"])
    
    train_losses, val_losses = train(model, train_dataloader, val_dataloader, config)

    # Save the losses
    with open('losses.pkl', 'wb') as f:
        pickle.dump({'train_losses': train_losses, 'val_losses': val_losses}, f)

    