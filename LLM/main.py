import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)



# Load dataset (streaming)
dataset = load_dataset("OpenAssistant/oasst1", split="train", streaming=True)

# Sample first 100k examples for GPU memory
max_examples = 100_000
dataset = dataset.take(max_examples)



tokenizer = AutoTokenizer.from_pretrained("gpt2")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

def format_example(example):
    return f"User: {example['text']}\nAI:"

# Lazy tokenization generator
def tokenize_generator(dataset):
    for ex in dataset:
        text = format_example(ex)
        tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
        yield tokens

# Flatten all tokens into a single tensor
from itertools import chain
token_gen = tokenize_generator(dataset)
all_tokens = list(chain.from_iterable(token_gen))
train_ids = torch.tensor(all_tokens, dtype=torch.long)
print("Total tokens:", train_ids.shape)




block_size = 256

def to_blocks(ids, block_size):
    n_blocks = len(ids) // block_size
    ids_trimmed = ids[:n_blocks * block_size]
    return ids_trimmed.view(n_blocks, block_size)

train_data = to_blocks(train_ids, block_size)
print("Train data shape:", train_data.shape)



def get_batch(split="train", batch_size=32):
    data = train_data
    idx = torch.randint(0, data.size(0), (batch_size,))
    batch = data[idx]
    x = batch[:, :-1].to(device)
    y = batch[:, 1:].to(device)
    return x, y

# Test batch
xb, yb = get_batch(batch_size=4)
print("Batch shapes:", xb.shape, yb.shape)



class GPTModel(nn.Module):
    def __init__(self, vocab_size, n_embd=512, n_head=8, n_layer=6, block_size=256):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=n_embd, nhead=n_head, batch_first=True)
            for _ in range(n_layer)
        ])
        self.ln = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)
        self.block_size = block_size

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.block_size, "Sequence too long"
        tok_emb = self.token_emb(idx)
        pos = torch.arange(T, device=idx.device)
        pos_emb = self.pos_emb(pos)[None, :, :]
        x = tok_emb + pos_emb
        for block in self.blocks:
            x = block(x)
        x = self.ln(x)
        logits = self.head(x)
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            return logits, loss
        return logits




vocab_size = tokenizer.vocab_size
model = GPTModel(vocab_size=vocab_size, block_size=block_size).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)


num_steps = 50000  # increase for better training

for step in range(num_steps):
    x, y = get_batch(batch_size=32)
    optimizer.zero_grad()
    logits, loss = model(x, y)
    loss.backward()
    optimizer.step()

    if step % 100 == 0:
        print(f"Step {step}, loss = {loss.item():.4f}")



@torch.no_grad()
def generate(model, idx, max_new_tokens=100, temperature=1.0, top_k=None, top_p=None):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.block_size:]
        logits = model(idx_cond)[:, -1, :] / temperature

        # top-k sampling
        if top_k is not None:
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = -float("Inf")

        # top-p (nucleus) sampling
        if top_p is not None:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
            sorted_indices_to_remove[:, 0] = 0
            indices_to_remove = sorted_indices[sorted_indices_to_remove]
            logits[:, indices_to_remove] = -float("Inf")

        probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, next_id), dim=1)
    return idx





def chat(model, tokenizer, block_size=256, temperature=0.8, top_k=50, max_new_tokens=100):
    history = "The following is a conversation between a human and an AI assistant.\n"
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["quit", "exit", "stop"]:
            break

        history += f"User: {user_input}\nAI:"
        input_ids = tokenizer(history, return_tensors="pt")["input_ids"].to(device)

        # crop to block_size
        if input_ids.size(1) > block_size:
            input_ids = input_ids[:, -block_size:]

        output_ids = generate(
            model, input_ids, max_new_tokens=max_new_tokens,
            temperature=temperature, top_k=top_k
        )

        decoded = tokenizer.decode(output_ids[0].tolist())
        reply = decoded.split("AI:")[-1].split("User:")[0].strip()
        print(f"AI: {reply}")
        history += f" {reply}\n"




chat(model, tokenizer, block_size=block_size)
