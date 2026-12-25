# imports
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from bpe_tokenizer import RegexTokenizer
from safetensors.torch import load_file
from torch import nn, optim


# Current Configuration
@dataclass
class GPTConfig:
    vocab_size: int = 8192
    block_size: int = 256
    n_layer: int = 8
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.1
    bias: bool = False
    rms_eps: float = 1e-6


@dataclass
class TrainConfig:
    batch_size: int = 16
    max_lr: float = 4e-4
    min_lr: float = 3e-5
    warmup_steps: int = 500
    max_steps: int = 10000
    weight_decay: float = 0.1
    eval_iters: int = 25


@dataclass
class GenConfig:
    temperature: float = 1.0
    top_k: int = 50
    top_p: float = None


# RoPE
class RotaryEmbeddings(nn.Module):
    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.base = base
        self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self._set_cos_sin_cache(max_seq_len)

    def _set_cos_sin_cache(self, seq_len: int):
        t = torch.arange(
            seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype
        )

        freqs = torch.outer(t, self.inv_freq)

        emb = torch.cat((freqs, freqs), dim=-1)

        self.register_buffer(
            "cos_cached", emb.cos()[None, None, :, :], persistent=False
        )
        self.register_buffer(
            "sin_cached", emb.sin()[None, None, :, :], persistent=False
        )

    def forward(self, x: torch.Tensor, seq_len: int):
        if seq_len > self.max_seq_len:
            self._set_cos_sin_cache(seq_len)

        return self.cos_cached[:, :, :seq_len, :], self.sin_cached[:, :, :seq_len, :]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    q_embd = (q * cos) + (rotate_half(q) * sin)
    k_embd = (k * cos) + (rotate_half(k) * sin)
    return q_embd, k_embd


# Multihead Attention module
class MultiHeadAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.hidden_size = config.n_embd
        self.n_head = config.n_head
        assert config.n_embd % config.n_head == 0
        self.head_dim = config.n_embd // config.n_head
        assert self.head_dim % 2 == 0
        self.dropout = nn.Dropout(config.dropout)
        self.W_q = nn.Linear(config.n_embd, config.n_embd)
        self.W_k = nn.Linear(config.n_embd, config.n_embd)
        self.W_v = nn.Linear(config.n_embd, config.n_embd)
        self.W_o = nn.Linear(config.n_embd, config.n_embd)

        self.rotary_emb = RotaryEmbeddings(dim=self.head_dim)

    def forward(self, x, kv_cache=None, start_pos=0):

        B, T, _ = x.shape
        q = self.W_q(x)
        k = self.W_k(x)
        v = self.W_v(x)

        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        cos, sin = self.rotary_emb(q, start_pos + T)

        cos = cos[:, :, start_pos : start_pos + T]
        sin = sin[:, :, start_pos : start_pos + T]

        q, k = apply_rope(q, k, cos, sin)

        if kv_cache is not None:
            past_k, past_v = kv_cache
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        new_kv_cache = (k, v)

        is_causal = T > 1
        out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)

        out = out.transpose(1, 2).contiguous().view(B, T, self.hidden_size)
        out = self.W_o(out)
        out = self.dropout(out)

        return out, new_kv_cache


# FFN with SwiGLU Activation
class FeedForward(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        hidden_size = config.n_embd
        intermediate_size = int((2 / 3) * 4 * hidden_size)
        self.w_gate = nn.Linear(hidden_size, intermediate_size)
        self.w_up = nn.Linear(hidden_size, intermediate_size)
        self.w_down = nn.Linear(intermediate_size, hidden_size)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        out = F.silu(self.w_gate(x)) * self.w_up(x)
        out = self.w_down(out)
        out = self.dropout(out)
        return out


# Block with RMSNorm
class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.mha = MultiHeadAttention(config)
        self.ffn = FeedForward(config)
        self.ln1 = nn.RMSNorm(config.n_embd, eps=config.rms_eps)
        self.ln2 = nn.RMSNorm(config.n_embd, eps=config.rms_eps)

    def forward(self, x, kv_cache=None, start_pos=0):
        attn_out, new_kv_cache = self.mha(
            self.ln1(x), kv_cache=kv_cache, start_pos=start_pos
        )
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x, new_kv_cache


# GPT Module with weight tying, weight init and KV cache
class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.dropout = nn.Dropout(config.dropout)
        self.ln = nn.RMSNorm(config.n_embd, eps=config.rms_eps)
        # self.lm_head = nn.Linear(hidden_size, vocab_size)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=config.bias)
        self.lm_head.weight = self.emb.weight  # Weight tying for added efficiency
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, x, y=None, kv_cache=None, start_pos=0):
        out = self.emb(x)
        out = self.dropout(out)

        new_caches = []

        for i, block in enumerate(self.blocks):
            layer_cache = kv_cache[i] if kv_cache is not None else None
            out, new_cache = block(out, kv_cache=layer_cache, start_pos=start_pos)
            new_caches.append(new_cache)

        out = self.ln(out)
        logits = self.lm_head(out)
        if y is not None:
            loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), y.reshape(-1))
            return logits, loss

        return logits, new_caches


# Sampling
def sample(logits, top_k: int = None, top_p: float = None, temperature: float = 1.0):
    if top_k is not None and top_p is not None:
        raise ValueError("Choose either top_k or top_p.")

    orig_device = logits.device
    logits = logits.detach().cpu()  # 32 KB transfer; avoids XPU 512 work-group limit

    if temperature != 1.0:
        logits = logits / temperature

    if top_k is not None:
        values, _ = torch.topk(logits, top_k)
        threshold = values[:, -1:]
        logits = logits.masked_fill(logits < threshold, float("-inf"))

    if top_p is not None:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)

        sorted_remove = cum_probs > top_p
        sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
        sorted_remove[..., 0] = False

        remove = torch.empty_like(sorted_remove)
        remove = remove.scatter_(-1, sorted_indices, sorted_remove)

        logits = logits.masked_fill(remove, float("-inf"))

    probs = F.softmax(logits, dim=-1)
    new_token = torch.multinomial(probs, num_samples=1)

    return new_token.to(orig_device)


# Generation with KV cache
def generate(max_tokens: int = 300):
    gen_config = GenConfig()
    model.eval()
    start_pos = 0
    kv_cache = None

    tokens = torch.zeros((1, 1), dtype=torch.long, device=device)

    with torch.no_grad():
        for _ in range(max_tokens):
            if kv_cache is None:
                idx = tokens
            else:
                idx = tokens[:, -1:]

            logits, kv_cache = model(idx, kv_cache=kv_cache, start_pos=start_pos)

            logits = logits[:, -1, :]

            new_token = sample(
                logits,
                top_k=gen_config.top_k,
                top_p=gen_config.top_p,
                temperature=gen_config.temperature,
            )

            tokens = torch.cat((tokens, new_token), dim=1)
            start_pos += 1

        tokens = tokens.squeeze(0).tolist()
        output = tokenizer.decode(tokens)
        print(output)


PROJECT_ROOT = Path(__file__).absolute().parent.parent.parent

device = torch.device("xpu" if torch.xpu.is_available() else "cpu")
tokenizer = RegexTokenizer()
tokenizer_path = PROJECT_ROOT / "checkpoints" / "tokenizer" / "tok_v2_ts_50mb.model"
tokenizer.load(tokenizer_path)

model_path = PROJECT_ROOT / "checkpoints" / "models" / "base_v2.1_8L_10k.safetensors"
model_config = GPTConfig()
train_config = TrainConfig()
model = GPT(model_config).to(device)

# only for loading smol_gpt_v2.1 weights (otherwise load_model() can be normally used)
state_dict = load_file(model_path)
# Strip "_orig_mod." prefix added by torch.compile during Colab training
clean_state_dict = {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}
model.load_state_dict(clean_state_dict, strict=False)
model.eval()

# for laoding the weights normally through a .pt format
# ckpt = torch.load(model_path, map_location=device, weights_only=True)
# model.load_state_dict(ckpt["model"])

with torch.inference_mode():
    generate(max_tokens=300)
