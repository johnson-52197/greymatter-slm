import math
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

d_model = 64
n_heads = 8
n_layers = 2
d_ff = 4 * d_model
d_k = d_model // n_heads

vocab_size = 1000
seq_len = 10
max_seq_len = 100
batch_size = 2

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_seq_len):
        super().__init__()
        pos_enc = torch.zeros((max_seq_len, d_model))
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        position = torch.arange(max_seq_len)[:, torch.newaxis]
        pos_enc[:, 0::2] = torch.sin(position * div_term)
        pos_enc[:, 1::2] = torch.cos(position * div_term)
        if hasattr(self, 'pos_enc'):
            delattr(self, 'pos_enc')
        self.register_buffer('pos_enc', pos_enc)

    def forward(self, x):
        x = x + self.pos_enc[:x.shape[1]]
        return x

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):

        super().__init__()

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        # d_model, d_model
        self.w_q = nn.Linear(self.d_model, self.d_model, bias=False)
        self.w_k = nn.Linear(self.d_model, self.d_model, bias=False)
        self.w_v = nn.Linear(self.d_model, self.d_model, bias=False)
        self.w_o = nn.Linear(self.d_model, self.d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):

        batch_size, seq_len, d_model = x.size()

        # batch_size, seq_len, d_model
        Q = self.w_q(x)
        K = self.w_k(x)
        V = self.w_v(x)

        # batch_size, n_heads, seq_len, d_k
        Q = Q.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        # batch_size, n_heads, seq_len, seq_len
        scores = torch.matmul(Q, K.transpose(2, 3)) / math.sqrt(self.d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # batch_size, n_heads, seq_len, d_k
        context = torch.matmul(attention_weights, V)

        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        output = self.w_o(context)

        return output

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        
        self.linear1 = nn.Linear(d_model, self.d_ff)
        self.linear2 = nn.Linear(self.d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))

class TransformerBlock(nn.Module):
    def __init__(self, d_model, d_ff, n_heads, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.multihead_attention = MultiHeadAttention(d_model=d_model, n_heads=n_heads) # convert to variable
        self.feedforward = FeedForward(d_model=d_model, d_ff=d_ff) # convert to variable
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.layer_norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        attn_output = self.multihead_attention(x, mask)
        residual_1 = self.layer_norm1(x + self.dropout1(attn_output))
        feedforward_output = self.feedforward(residual_1)
        residual_2 = self.layer_norm2(residual_1 + self.dropout2(feedforward_output))
        return residual_2

class GreyMatter(nn.Module):
    def __init__(self, d_model, n_heads, vocab_size, n_layers, d_ff, max_seq_len, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.embeddings = nn.Embedding(vocab_size, d_model)
        self.position_encoding = PositionalEncoding(d_model, max_seq_len)
        self.layers = nn.ModuleList([
            TransformerBlock(d_model=d_model, d_ff=d_ff, n_heads=n_heads) 
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.output_projection = nn.Linear(d_model, vocab_size)
        self.dropout = nn.Dropout(dropout)

        # self.init_weights()

    def init_weights(self):
        pass

    def get_parameter_count(self):
        """Calculate total number of parameters"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        
        # Detailed breakdown
        print("\nParameter breakdown:")
        for name, module in self.named_modules():
            if len(list(module.children())) == 0:  # leaf modules only
                params = sum(p.numel() for p in module.parameters())
                if params > 0:
                    print(f"  {name}: {params:,}")
        
        return total_params, trainable_params

    def generate_causal_mask(self, seq_len, device):
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
        return mask.unsqueeze(0).unsqueeze(0)

    def forward(self, input_ids, mask=None):
        x = self.embeddings(input_ids) * math.sqrt(self.d_model)
        x = self.position_encoding(x)
        x = self.dropout(x)

        if mask is None:
            mask = self.generate_causal_mask(input_ids.shape[1], input_ids.device)

        for layer in self.layers:
            x = layer(x, mask)

        x = self.norm(x)

        output = self.output_projection(x)

        return output