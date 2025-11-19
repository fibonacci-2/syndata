import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import GPT2Tokenizer
import pandas as pd
from sklearn.model_selection import train_test_split
import os
import time

os.environ['HF_TOKEN'] = ''

# ==================== HYPERPARAMETERS ====================
# GPT-2 Small Architecture (124M parameters)
VOCAB_SIZE = 50257
NUM_SUBREDDITS = 316
EMBED_DIM = 768
NUM_HEADS = 12
NUM_LAYERS = 12
HIDDEN_DIM = 3072
LATENT_DIM = 768
SUBREDDIT_EMBED_DIM = 768

# Training
BATCH_SIZE = 96
LEARNING_RATE = 1e-4
NUM_EPOCHS = 200
DROPOUT_RATE = 0.1
GRAD_CLIP = 1.0

# Generation
MAX_LENGTH = 80
TEMPERATURE = 0.8
GEN_INTERVAL = 2

# ==================== DEVICE CONFIG ====================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
num_gpus = torch.cuda.device_count()
print(f'Using {num_gpus} GPUs: {[torch.cuda.get_device_name(i) for i in range(num_gpus)]}')

# ==================== TOKENIZER ====================
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

# ==================== MODEL COMPONENTS ====================
class SubredditTokenizer(nn.Module):
    def __init__(self, num_subreddits, subreddit_embed_dim=SUBREDDIT_EMBED_DIM, output_dim=EMBED_DIM):
        super().__init__()
        self.subreddit_embedding = nn.Embedding(num_subreddits, subreddit_embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(subreddit_embed_dim, output_dim),
            nn.GELU(),
            nn.Dropout(DROPOUT_RATE),
            nn.Linear(output_dim, output_dim)
        )
        self.layer_norm = nn.LayerNorm(output_dim)

    def forward(self, context_subreddit_ids, target_subreddit_ids):
        context_emb = self.layer_norm(self.mlp(self.subreddit_embedding(context_subreddit_ids)))
        target_emb = self.layer_norm(self.mlp(self.subreddit_embedding(target_subreddit_ids)))
        return context_emb, target_emb

class PostEncoder(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM,
                 num_heads=NUM_HEADS, num_layers=NUM_LAYERS):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.layer_norm = nn.LayerNorm(embed_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            dropout=DROPOUT_RATE,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, post_tokens):
        x = self.token_embedding(post_tokens)
        x = self.layer_norm(x)
        encoded = self.transformer(x)
        pooled = encoded.mean(dim=1)
        return pooled

def reparameterize(mu, logvar):
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + eps * std

class StyleAwareDecoder(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, latent_dim=LATENT_DIM, hidden_dim=HIDDEN_DIM):
        super().__init__()
        self.latent_to_embed = nn.Linear(latent_dim, EMBED_DIM)
        self.layer_norm = nn.LayerNorm(EMBED_DIM)
        
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=EMBED_DIM,
            nhead=NUM_HEADS,
            dim_feedforward=hidden_dim,
            dropout=DROPOUT_RATE,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=NUM_LAYERS)
        self.output = nn.Linear(EMBED_DIM, vocab_size)

    def forward(self, z, target_style_emb):
        batch_size, seq_len = z.size(0), MAX_LENGTH
        memory = self.latent_to_embed(z).unsqueeze(1).repeat(1, seq_len, 1)
        memory = self.layer_norm(memory)
        style_memory = target_style_emb.unsqueeze(1).repeat(1, seq_len, 1)
        decoded = self.decoder(memory, style_memory)
        output = self.output(decoded)
        return output

class StyleTransferVAE(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, num_subreddits=NUM_SUBREDDITS, latent_dim=LATENT_DIM):
        super().__init__()
        self.subreddit_tokenizer = SubredditTokenizer(num_subreddits, output_dim=EMBED_DIM)
        self.post_encoder = PostEncoder(vocab_size, embed_dim=EMBED_DIM)
        self.fc_mu = nn.Linear(EMBED_DIM * 2, latent_dim)
        self.fc_logvar = nn.Linear(EMBED_DIM * 2, latent_dim)
        self.decoder = StyleAwareDecoder(vocab_size, latent_dim, hidden_dim=HIDDEN_DIM)

    def forward(self, context_post, context_subreddit, target_subreddit):
        context_sub_emb, target_sub_emb = self.subreddit_tokenizer(context_subreddit, target_subreddit)
        post_emb = self.post_encoder(context_post)
        combined = torch.cat([context_sub_emb, post_emb], dim=-1)
        mu = self.fc_mu(combined)
        logvar = self.fc_logvar(combined)
        z = reparameterize(mu, logvar)
        reconstructed = self.decoder(z, target_sub_emb)
        return reconstructed, mu, logvar

# ==================== DATASET ====================
class SubredditDataset(Dataset):
    def __init__(self, texts, context_subreddits, target_subreddits, tokenizer, cond2id, max_len=MAX_LENGTH):
        self.texts = texts
        self.context_subreddits = context_subreddits
        self.target_subreddits = target_subreddits
        self.tokenizer = tokenizer
        self.cond2id = cond2id
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        context_cond = self.context_subreddits[idx]
        target_cond = self.target_subreddits[idx]

        context_id = torch.tensor(self.cond2id[context_cond], dtype=torch.long)
        target_id = torch.tensor(self.cond2id[target_cond], dtype=torch.long)

        enc = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        text_ids = enc["input_ids"].squeeze(0)
        return text_ids, context_id, target_id

# ==================== LOSS & GENERATION ====================
def vae_loss(reconstructed, original, mu, logvar):
    recon_loss = F.cross_entropy(
        reconstructed.view(-1, reconstructed.size(-1)),
        original.view(-1),
        ignore_index=tokenizer.pad_token_id
    )
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kl

def generate_text(model, context_text, context_subreddit, target_subreddit, cond2id, max_length=MAX_LENGTH, temperature=TEMPERATURE):
    model.eval()
    context_id = torch.tensor([cond2id[context_subreddit]], dtype=torch.long).to(device)
    target_id = torch.tensor([cond2id[target_subreddit]], dtype=torch.long).to(device)

    enc = tokenizer(context_text, return_tensors="pt", truncation=True, max_length=max_length)
    context_tokens = enc["input_ids"].to(device)

    with torch.no_grad():
        _, target_emb = model.module.subreddit_tokenizer(context_id, target_id)
        post_emb = model.module.post_encoder(context_tokens)
        combined = torch.cat([target_emb, post_emb], dim=-1)
        mu = model.module.fc_mu(combined)
        logvar = model.module.fc_logvar(combined)
        z = reparameterize(mu, logvar)

        batch_size, seq_len = z.size(0), max_length
        memory = model.module.decoder.latent_to_embed(z).unsqueeze(1).repeat(1, seq_len, 1)
        style_memory = target_emb.unsqueeze(1).repeat(1, seq_len, 1)

        input_ids = torch.tensor([[tokenizer.bos_token_id]], dtype=torch.long).to(device)
        generated = input_ids

        for _ in range(max_length - 1):
            decoded = model.module.decoder.decoder(memory[:, :generated.size(1), :], style_memory[:, :generated.size(1), :])
            next_token_logits = model.module.decoder.output(decoded[:, -1, :]) / temperature
            next_token_probs = F.softmax(next_token_logits, dim=-1)
            next_token_id = torch.multinomial(next_token_probs, num_samples=1)

            if next_token_id.item() == tokenizer.eos_token_id:
                break
            generated = torch.cat([generated, next_token_id], dim=1)

    return tokenizer.decode(generated[0].cpu().numpy(), skip_special_tokens=True)

# ==================== DATA LOADING ====================
def load_data_from_df():
    df = pd.read_csv('dep.csv')
    df = df.dropna(subset=["selftext", "subreddit"])
    texts = df["selftext"].tolist()
    subreddits = df["subreddit"].tolist()
    return texts, subreddits

texts, subreddits = load_data_from_df()
print(f"Found {len(texts)} samples across {len(set(subreddits))} subreddits")

unique_conditions = list(set(subreddits))
cond2id = {c: i for i, c in enumerate(unique_conditions)}
num_conditions = len(cond2id)

import random
target_subreddits = []
for context_sub in subreddits:
    possible_targets = [s for s in unique_conditions if s != context_sub]
    target_subreddits.append(random.choice(possible_targets))

train_texts, test_texts, train_context, test_context, train_target, test_target = train_test_split(
    texts, subreddits, target_subreddits, test_size=0.2, random_state=42
)

train_dataset = SubredditDataset(train_texts, train_context, train_target, tokenizer, cond2id)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)

val_dataset = SubredditDataset(test_texts, test_context, test_target, tokenizer, cond2id)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

# ==================== MODEL & OPTIMIZER ====================
model = StyleTransferVAE(vocab_size=tokenizer.vocab_size, num_subreddits=num_conditions)
if num_gpus > 1:
    model = nn.DataParallel(model)
model = model.to(device)

optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

# ==================== TRAINING LOOP ====================
print("Starting training...")
global_step = 0
for epoch in range(NUM_EPOCHS):
    model.train()
    total_train_loss = 0
    epoch_start_time = time.time()
    
    for batch_idx, (text_input, context_id, target_id) in enumerate(train_loader):
        batch_start_time = time.time()
        text_input = text_input.to(device, non_blocking=True)
        context_id = context_id.to(device, non_blocking=True)
        target_id = target_id.to(device, non_blocking=True)
        
        optimizer.zero_grad()
        reconstructed, mu, logvar = model(text_input, context_id, target_id)
        loss = vae_loss(reconstructed, text_input, mu, logvar)
        
        loss.backward()
        
        # Calculate gradient norm
        total_norm = 0.0
        for p in model.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        
        batch_time = (time.time() - batch_start_time) * 1000  # ms
        tokens_processed = text_input.numel()
        tokens_per_sec = tokens_processed / (batch_time / 1000) if batch_time > 0 else 0
        
        total_train_loss += loss.item()
        global_step += 1
        
        if batch_idx % 100 == 0:
            print(f"step {global_step} | loss: {loss.item():.6f} | lr: {scheduler.get_last_lr()[0]:.4e} | norm: {total_norm:.4f} | dt: {batch_time:.2f}ms | tok/sec: {tokens_per_sec:.2f}")

    avg_train_loss = total_train_loss / len(train_loader)
    scheduler.step()
    
    epoch_time = (time.time() - epoch_start_time) * 1000  # ms
    
    if (epoch + 1) % GEN_INTERVAL == 0:
        model.eval()
        total_val_loss = 0
        val_start_time = time.time()
        
        with torch.no_grad():
            for text_input_val, context_id_val, target_id_val in val_loader:
                text_input_val = text_input_val.to(device, non_blocking=True)
                context_id_val = context_id_val.to(device, non_blocking=True)
                target_id_val = target_id_val.to(device, non_blocking=True)
                reconstructed_val, mu_val, logvar_val = model(text_input_val, context_id_val, target_id_val)
                val_loss = vae_loss(reconstructed_val, text_input_val, mu_val, logvar_val)
                total_val_loss += val_loss.item()

        avg_val_loss = total_val_loss / len(val_loader)
        val_time = (time.time() - val_start_time) * 1000  # ms

        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
        print(f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Epoch Time: {epoch_time:.2f}ms | Val Time: {val_time:.2f}ms")

        print("\n--- Generated Samples ---")
        test_indices = random.sample(range(len(test_texts)), min(3, len(test_texts)))
        for idx in test_indices:
            context_text = test_texts[idx][:100] + "..." if len(test_texts[idx]) > 100 else test_texts[idx]
            context_sub = test_context[idx]
            target_sub = test_target[idx]
            generated = generate_text(model, test_texts[idx], context_sub, target_sub, cond2id)
            print(f"Context ({context_sub}): {context_text}")
            print(f"Generated ({target_sub}): {generated}")
            print("-" * 80)
        print("\n")
    else:
        print(f"Epoch {epoch+1}/{NUM_EPOCHS} - Train Loss: {avg_train_loss:.4f} | Epoch Time: {epoch_time:.2f}ms")

print("Training completed!")
