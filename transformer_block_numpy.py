import numpy as np

class TransformerEncoder:
    def __init__(self, vocab_size, d_model, n_heads, n_layers, max_seq_len, d_ff=None):
        """
        Transformer Encoder implementation in NumPy
        
        Args:
            vocab_size: Size of vocabulary
            d_model: Model dimension (must be divisible by n_heads)
            n_heads: Number of attention heads
            n_layers: Number of transformer blocks
            max_seq_len: Maximum sequence length for positional encoding
            d_ff: Feed-forward dimension (defaults to 4 * d_model)
        """
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.max_seq_len = max_seq_len
        self.d_ff = d_ff if d_ff else 4 * d_model
        self.d_k = d_model // n_heads  # dimension per head
        
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        
        # Initialize parameters
        self._init_parameters()
        
        # Precompute positional encodings
        self.pos_encoding = self._create_positional_encoding()
    
    def _init_parameters(self):
        """Initialize all model parameters"""
        # Token embeddings
        self.token_embeddings = np.random.normal(0, 0.02, (self.vocab_size, self.d_model))
        
        # Parameters for each layer
        self.layers = []
        for _ in range(self.n_layers):
            layer = {
                # Multi-head attention parameters
                'W_q': np.random.normal(0, 0.02, (self.d_model, self.d_model)),
                'W_k': np.random.normal(0, 0.02, (self.d_model, self.d_model)),
                'W_v': np.random.normal(0, 0.02, (self.d_model, self.d_model)),
                'W_o': np.random.normal(0, 0.02, (self.d_model, self.d_model)),
                
                # Feed-forward parameters
                'W_ff1': np.random.normal(0, 0.02, (self.d_model, self.d_ff)),
                'b_ff1': np.zeros(self.d_ff),
                'W_ff2': np.random.normal(0, 0.02, (self.d_ff, self.d_model)),
                'b_ff2': np.zeros(self.d_model),
                
                # Layer norm parameters
                'ln1_gamma': np.ones(self.d_model),
                'ln1_beta': np.zeros(self.d_model),
                'ln2_gamma': np.ones(self.d_model),
                'ln2_beta': np.zeros(self.d_model),
            }
            self.layers.append(layer)
    
    def _create_positional_encoding(self):
        """Create sinusoidal positional encodings"""
        pos_enc = np.zeros((self.max_seq_len, self.d_model))
        
        position = np.arange(self.max_seq_len)[:, np.newaxis]
        div_term = np.exp(np.arange(0, self.d_model, 2) * -(np.log(10000.0) / self.d_model))
        
        pos_enc[:, 0::2] = np.sin(position * div_term)
        pos_enc[:, 1::2] = np.cos(position * div_term)
        
        return pos_enc
    
    def layer_norm(self, x, gamma, beta, eps=1e-6):
        """Layer normalization"""
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        return gamma * (x - mean) / np.sqrt(var + eps) + beta
    
    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        """
        Compute scaled dot-product attention
        
        Args:
            Q: Query matrix (batch_size, seq_len, d_k)
            K: Key matrix (batch_size, seq_len, d_k) 
            V: Value matrix (batch_size, seq_len, d_k)
            mask: Attention mask (optional)
        
        Returns:
            attention_output, attention_weights
        """
        # Compute attention scores
        scores = np.matmul(Q, K.transpose(0, 2, 1)) / np.sqrt(self.d_k)
        
        # Apply mask if provided (set masked positions to large negative value)
        if mask is not None:
            scores = np.where(mask, scores, -1e9)
        
        # Apply softmax
        attention_weights = self.softmax(scores)
        
        # Apply attention to values
        attention_output = np.matmul(attention_weights, V)
        
        return attention_output, attention_weights
    
    def softmax(self, x):
        """Numerically stable softmax"""
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)
    
    def multi_head_attention(self, x, layer_params, mask=None):
        """
        Multi-head attention mechanism
        
        Args:
            x: Input tensor (batch_size, seq_len, d_model)
            layer_params: Dictionary containing W_q, W_k, W_v, W_o
            mask: Attention mask
        
        Returns:
            Multi-head attention output
        """
        batch_size, seq_len, _ = x.shape
        
        # Linear projections for Q, K, V
        Q = np.matmul(x, layer_params['W_q'])
        K = np.matmul(x, layer_params['W_k'])
        V = np.matmul(x, layer_params['W_v'])
        
        # Reshape for multi-head attention
        # (batch_size, seq_len, d_model) -> (batch_size, seq_len, n_heads, d_k)
        Q = Q.reshape(batch_size, seq_len, self.n_heads, self.d_k).transpose(0, 2, 1, 3)
        K = K.reshape(batch_size, seq_len, self.n_heads, self.d_k).transpose(0, 2, 1, 3)
        V = V.reshape(batch_size, seq_len, self.n_heads, self.d_k).transpose(0, 2, 1, 3)
        
        # Apply attention for each head
        attention_outputs = []
        for h in range(self.n_heads):
            attn_out, _ = self.scaled_dot_product_attention(Q[:, h], K[:, h], V[:, h], mask)
            attention_outputs.append(attn_out)
        
        # Concatenate heads
        concat_attention = np.concatenate(attention_outputs, axis=-1)
        
        # Final linear projection
        output = np.matmul(concat_attention, layer_params['W_o'])
        
        return output
    
    def feed_forward(self, x, layer_params):
        """
        Position-wise feed-forward network
        
        Args:
            x: Input tensor (batch_size, seq_len, d_model)
            layer_params: Dictionary containing FF parameters
        
        Returns:
            Feed-forward output
        """
        # First linear layer + ReLU
        hidden = np.matmul(x, layer_params['W_ff1']) + layer_params['b_ff1']
        hidden = np.maximum(0, hidden)  # ReLU activation
        
        # Second linear layer
        output = np.matmul(hidden, layer_params['W_ff2']) + layer_params['b_ff2']
        
        return output
    
    def forward(self, token_ids, mask=None):
        """
        Forward pass through the transformer encoder
        
        Args:
            token_ids: Token indices (batch_size, seq_len)
            mask: Attention mask (batch_size, seq_len, seq_len)
        
        Returns:
            Encoded representations (batch_size, seq_len, d_model)
        """
        batch_size, seq_len = token_ids.shape
        
        # Token embeddings
        x = self.token_embeddings[token_ids]
        
        # Add positional encodings
        x = x + self.pos_encoding[:seq_len]
        
        # Scale embeddings
        x = x * np.sqrt(self.d_model)
        
        # Pass through each transformer layer
        for layer_params in self.layers:
            # Multi-head attention with residual connection and layer norm
            attn_output = self.multi_head_attention(x, layer_params, mask)
            x = self.layer_norm(x + attn_output, layer_params['ln1_gamma'], layer_params['ln1_beta'])
            
            # Feed-forward with residual connection and layer norm
            ff_output = self.feed_forward(x, layer_params)
            x = self.layer_norm(x + ff_output, layer_params['ln2_gamma'], layer_params['ln2_beta'])
        
        return x

# Example usage and testing
if __name__ == "__main__":
    # Initialize model
    model = TransformerEncoder(
        vocab_size=1000,
        d_model=64,
        n_heads=8,
        n_layers=2,
        max_seq_len=100
    )
    
    # Create sample input
    batch_size = 2
    seq_len = 10
    token_ids = np.random.randint(0, 1000, (batch_size, seq_len))
    
    # Forward pass
    output = model.forward(token_ids)
    print(f"Input shape: {token_ids.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Sample output (first token): {output[0, 0, :5]}")
    
    # Test with attention mask (mask out padding tokens)
    mask = np.ones((batch_size, seq_len, seq_len))
    mask[:, :, -2:] = 0  # Mask last 2 positions
    output_masked = model.forward(token_ids, mask)
    print(f"Masked output shape: {output_masked.shape}")
