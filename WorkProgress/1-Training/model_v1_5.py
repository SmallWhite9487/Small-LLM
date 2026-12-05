import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class CausalAttention(nn.Module):
    def __init__(self, emb_dim, num_heads, dropout):
        super().__init__()
        if emb_dim % num_heads:
            raise ValueError("Embedding dimension must be divisible by the number of heads.")
        self.num_heads = num_heads
        self.head_dim = emb_dim // num_heads
        self.qkv = nn.Linear(emb_dim, 3 * emb_dim, bias=False)
        self.output = nn.Linear(emb_dim, emb_dim)
        self.dropout = dropout

    def forward(self, x):
        batch, length, dimensions = x.shape
        query, key, value = self.qkv(x).chunk(3, dim=-1)
        query, key, value = (
            tensor.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
            for tensor in (query, key, value)
        )
        context = F.scaled_dot_product_attention(
            query, key, value, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        return self.output(context.transpose(1, 2).contiguous().view(batch, length, dimensions))


class Block(nn.Module):
    def __init__(self, emb_dim, num_heads, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(emb_dim)
        self.attention = CausalAttention(emb_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(emb_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim), nn.GELU(),
            nn.Linear(4 * emb_dim, emb_dim), nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.feed_forward(self.norm2(x))


class GPTV15(nn.Module):
    def __init__(self, vocab_size, emb_dim, context_length, num_heads, num_layers,
                 dropout=0.0, weight_tying=True, use_checkpointing=False):
        super().__init__()
        self.context_length = context_length
        self.use_checkpointing = use_checkpointing
        self.token_embedding = nn.Embedding(vocab_size, emb_dim)
        self.position_embedding = nn.Embedding(context_length, emb_dim)
        self.embedding_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(emb_dim, num_heads, dropout) for _ in range(num_layers))
        self.final_norm = nn.LayerNorm(emb_dim)
        self.output_head = nn.Linear(emb_dim, vocab_size, bias=False)
        self.apply(self._initialize)
        if weight_tying:
            self.output_head.weight = self.token_embedding.weight

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward_hidden(self, input_ids):
        length = input_ids.shape[1]
        if length > self.context_length:
            raise ValueError(f"Input length {length} exceeds context length {self.context_length}.")
        x = self.token_embedding(input_ids) + self.position_embedding(
            torch.arange(length, device=input_ids.device)
        )
        x = self.embedding_dropout(x)
        for block in self.blocks:
            if self.use_checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return self.final_norm(x)

    def forward(self, input_ids, targets=None, last_token_only=False):
        x = self.forward_hidden(input_ids)
        if last_token_only:
            if targets is not None:
                raise ValueError("last_token_only cannot be used with training targets.")
            x = x[:, -1:, :]
        logits = self.output_head(x)
        loss = None if targets is None else F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens, temperature, top_k, eos_token_id,
                 stop_token_sequences=None, stop_callback=None, repetition_penalty=1.0):
        if temperature <= 0 or top_k < 1 or repetition_penalty < 1:
            raise ValueError("Sampling temperature and top_k must be positive; repetition penalty must be at least 1.")
        prompt_length = input_ids.size(1)
        for _ in range(max_new_tokens):
            logits, _ = self(input_ids[:, -self.context_length:], last_token_only=True)
            next_logits = logits[:, -1, :] / temperature
            generated = input_ids[:, prompt_length:]
            if repetition_penalty != 1.0 and generated.size(1):
                repeated = next_logits.gather(1, generated)
                repeated = torch.where(repeated < 0, repeated * repetition_penalty, repeated / repetition_penalty)
                next_logits.scatter_(1, generated, repeated)
            threshold = torch.topk(next_logits, min(top_k, next_logits.shape[-1])).values[:, -1:]
            next_logits = next_logits.masked_fill(next_logits < threshold, float("-inf"))
            token = torch.multinomial(torch.softmax(next_logits, dim=-1), 1)
            input_ids = torch.cat((input_ids, token), dim=1)
            if torch.all(token == eos_token_id):
                break
            if stop_token_sequences and any(
                input_ids.size(1) >= len(sequence)
                and torch.equal(input_ids[0, -len(sequence):], input_ids[0].new_tensor(sequence))
                for sequence in stop_token_sequences
            ):
                break
            if stop_callback is not None and stop_callback(input_ids[0]):
                break
        return input_ids
