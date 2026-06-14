#Imports
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import plotly.graph_objects as go
from pathlib import Path
import math
import time

PROJECT_ROOT = Path(__file__).absolute().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

#Loading my BPE tokenizer package
from my_tokenizer.gpt_bpe_tokenizer.serialization import load_tokenizer
from my_tokenizer.gpt_bpe_tokenizer.regex_tokenizer import RegexTokenizer

#Loading the dataset
dataset_path = PROJECT_ROOT / "datasets" / "tinyphilosopher.txt"
with open(dataset_path, 'r', encoding = 'utf-8') as f:
    text = f.read()

tokenizer = load_tokenizer(RegexTokenizer, PROJECT_ROOT / "checkpoints" / "tokenizer" / "gpt4tokenizer.model")

#DataLoader class
class DataLoaderLite:
    def __init__(self, tokens, batch_size, context_len, device):
        self.tokens = tokens
        self.batch_size = batch_size
        self.context_len = context_len
        self.device = device
        self.current_position = 0

    def next_batch(self):
        if self.current_position + self.batch_size * self.context_len + 1 > len(self.tokens):
            self.current_position = 0
        batch_data = self.tokens[self.current_position: self.current_position + self.batch_size * self.context_len + 1]
        x = batch_data[:-1].view(self.batch_size, self.context_len)
        y = batch_data[1:].view(self.batch_size, self.context_len)
        self.current_position += self.batch_size * self.context_len

        return x.to(self.device), y.to(self.device)

#Multihead Attention module
class MultiHeadAttention(nn.Module):
    def __init__(self, n_head, hidden_size, dropout=0.1):
        super().__init__()
        assert hidden_size % n_head == 0 
        self.n_head = n_head
        self.head_dim = hidden_size // n_head
        self.hidden_size = hidden_size
        self.dropout = nn.Dropout(dropout)
        self.W_q = nn.Linear(hidden_size, hidden_size)
        self.W_k = nn.Linear(hidden_size, hidden_size)
        self.W_v = nn.Linear(hidden_size, hidden_size)
        self.W_o = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):

        B, T, C = x.shape
        q = self.W_q(x)
        k = self.W_k(x)
        v = self.W_v(x)

        q = q.view(B, T, self.n_head, self.head_dim).transpose(1,2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1,2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1,2)

        # scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        # mask = torch.tril(torch.ones(T, T, device=x.device))
        # scores = scores.masked_fill(mask == 0, float("-inf"))
        # weights = F.softmax(scores, dim=-1)
        # out = weights @ v
        out = F.scaled_dot_product_attention(q, k, v, is_causal= True)

        out = out.transpose(1, 2)
        out = out.reshape(B, T, self.hidden_size)
        out = self.W_o(out) 
        out = self.dropout(out)

        return out

#Feedforward Neural Network class
class FeedForward(nn.Module):
    def __init__(self, hidden_size, dropout=0.1):
        super().__init__()
        self.layer1 = nn.Linear(hidden_size, 4* hidden_size)
        self.activation = nn.GELU()
        self.layer2 = nn.Linear(4* hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        out = self.layer1(x)
        out = self.activation(out)
        out = self.layer2(out)
        out = self.dropout(out)
        return out

#A single block containing the attention layer and the feedforward neural networks
class Block(nn.Module):
    def __init__(self, n_head, hidden_size, dropout):
        super().__init__()
        self.mha = MultiHeadAttention(n_head, hidden_size, dropout)
        self.ffn = FeedForward(hidden_size, dropout)
        self.ln1 = nn.LayerNorm(hidden_size)
        self.ln2 = nn.LayerNorm(hidden_size)

    def forward(self, x):
        x = x + self.mha(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x 

#The GPT model class
class GPT(nn.Module):
    def __init__(self, vocab_size, hidden_size, n_head, n_layer, context_len, dropout=0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.emb = nn.Embedding(vocab_size, hidden_size)
        self.pos_emb = nn.Embedding(context_len, hidden_size)
        self.blocks = nn.ModuleList([Block(n_head, hidden_size, dropout) for _ in range(n_layer)])
        self.dropout = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(hidden_size)
        # self.lm_head = nn.Linear(hidden_size, vocab_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.lm_head.weight = self.emb.weight # Weight tying for added efficiency
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, x, y=None):
        B, T = x.shape
        out = self.emb(x) + self.pos_emb(torch.arange(T, device=x.device))
        out = self.dropout(out)
        for block in self.blocks:
            out = block(out)
        out = self.ln(out)
        logits = self.lm_head(out)
        loss = None
        if y is not None:
            loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), y.reshape(-1))

        return logits, loss

torch.manual_seed(42)

#Encoding and splitting the dataset
ids = torch.tensor(tokenizer.encode(text))

train_size = int(0.9 * len(ids))
train_tokens = ids[:train_size]
test_tokens = ids[train_size:]

#Hyperparameters of the model
batch_size = 64
context_len = 128
hidden_size = 256
n_head = 8
n_layer = 4
max_lr = 3e-4
min_lr = max_lr * 0.1
warmup_steps = 200
max_steps = 5000
weight_decay = 0.1
vocab_size = 1024
eval_iters = 25
dropout = 0.1
temperature = 1.0
k = 50

#The weight decay is not entirely correct, layernorm and biases shouldn't receive it, will resolve this later

model = GPT(vocab_size, hidden_size, n_head, n_layer, context_len)
optimizer = optim.AdamW(model.parameters(), lr=max_lr, weight_decay=weight_decay)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
train_loader = DataLoaderLite(train_tokens, batch_size, context_len, device)
test_loader = DataLoaderLite(test_tokens, batch_size, context_len, device)

#Helper function to get loss for each step (cosine decay loss)
def get_lr(step):
    if step < warmup_steps:
        return max_lr * (step+1) / warmup_steps
    if step > max_steps:
        return min_lr
    
    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)

#Mean loss calculation across the dataset
@torch.no_grad()
def estimate_loss(loader, eval_iters=25):
    model.eval()
    saved_position = loader.current_position
    losses = []
    for _ in range(eval_iters):
        
        x, y = loader.next_batch()
        logits, loss = model(x, y)        
        losses.append(loss.item())

    loader.current_position = saved_position
    model.train()
    return sum(losses) / len(losses)

#Training loop
train_losses = []
val_losses = []
model.train()
for i in range(max_steps):
 
    t0 = time.time()
    optimizer.zero_grad()
    #Forward pass
    #sample batch
    x, y = train_loader.next_batch()
    _, loss = model(x, y)

    #Backward pass
    loss.backward()
    
    #Gradient Clipping
    norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    
    #Update
    lr = get_lr(i)
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    optimizer.step()

    dt = (time.time() - t0)*1000
    #Print loss
    if i%100 == 0:
        train_loss = estimate_loss(train_loader)
        val_loss = estimate_loss(test_loader)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        print(f"Step:{i}/{max_steps} | lr:{lr:.2e} | norm:{norm:.4f} | dt:{dt:.2f}ms | train loss:{train_loss:.4f} | test_loss:{val_loss:.4f}")

#Sampling from the model
model.eval()
with torch.no_grad():
    max_tokens = 300
    tokens = torch.zeros((1, 1), dtype=torch.long, device=device)

    for _ in range(max_tokens):

        context = tokens[:, -context_len:]
        logits, _ = model(context)
        logits = logits[:, -1, :]

        values, _ = torch.topk(logits, k)
        threshold = values[:, -1:]
        logits = logits.masked_fill(logits < threshold, float("-inf"))

        probs = F.softmax(logits / temperature, dim=-1)
        new_token = torch.multinomial(probs, num_samples= 1)
        tokens = torch.cat((tokens, new_token), dim=1)

    tokens = tokens.squeeze(0).tolist()
    output = tokenizer.decode(tokens)
    print(output)

#Saving the model
checkpoint = {
    "model" : model.state_dict(),
    "optimizer" : optimizer.state_dict(),
    "step" : max_steps,
}
torch.save(checkpoint, PROJECT_ROOT / "checkpoints" / "model" / "checkpoint1.pt")