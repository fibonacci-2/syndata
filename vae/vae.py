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
import random

os.environ['HF_TOKEN'] = ''

# ==================== HYPERPARAMETERS ====================
# Adjusted for gender conditioning (simpler task)
VOCAB_SIZE = 50257
NUM_GENDERS = 2  # M or W
EMBED_DIM = 2048  # Reduced from 768
NUM_HEADS = 16    # Reduced from 12
NUM_LAYERS = 22   # Reduced from 12
HIDDEN_DIM = 2048 # Reduced from 3072
LATENT_DIM = 2048  # Reduced from 768

# Training - adjusted for gender conditioning
BATCH_SIZE = 128  # Increased since gender is simpler than subreddits
LEARNING_RATE = 5e-5  # Lower for more stable training
NUM_EPOCHS = 100     # Reduced since gender patterns might be simpler
DROPOUT_RATE = 0.1
GRAD_CLIP = 1.0

# Generation
MAX_LENGTH = 80
TEMPERATURE = 0.8
GEN_INTERVAL = 1  # Generate every epoch for gender analysis

# ==================== DEVICE CONFIG ====================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
num_gpus = torch.cuda.device_count()
print(f'Using {num_gpus} GPUs: {[torch.cuda.get_device_name(i) for i in range(num_gpus)]}')

# ==================== TOKENIZER ====================
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

# ==================== MODEL COMPONENTS ====================
# class GenderConditioner(nn.Module):
#     def __init__(self, num_genders, gender_embed_dim=GENDER_EMBED_DIM, output_dim=EMBED_DIM):
#         super().__init__()
#         self.gender_embedding = nn.Embedding(num_genders, gender_embed_dim)
#         self.mlp = nn.Sequential(
#             nn.Linear(gender_embed_dim, output_dim),
#             nn.GELU(),
#             nn.Dropout(DROPOUT_RATE),
#             nn.Linear(output_dim, output_dim)
#         )
#         self.layer_norm = nn.LayerNorm(output_dim)

#     def forward(self, context_gender_ids, target_gender_ids):
#         context_emb = self.layer_norm(self.mlp(self.gender_embedding(context_gender_ids)))
#         target_emb = self.layer_norm(self.mlp(self.gender_embedding(target_gender_ids)))
#         return context_emb, target_emb
    
class SimpleGenderConditioner(nn.Module):
    def __init__(self, num_genders, output_dim=EMBED_DIM):
        super().__init__()
        # Direct embedding from 2 genders to output dimension
        self.gender_embedding = nn.Embedding(num_genders, output_dim)
        self.layer_norm = nn.LayerNorm(output_dim)

    def forward(self, context_gender_ids, target_gender_ids):
        context_emb = self.layer_norm(self.gender_embedding(context_gender_ids))
        target_emb = self.layer_norm(self.gender_embedding(target_gender_ids))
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

class GenderAwareDecoder(nn.Module):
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

    def forward(self, z, target_gender_emb):
        batch_size, seq_len = z.size(0), MAX_LENGTH
        memory = self.latent_to_embed(z).unsqueeze(1).repeat(1, seq_len, 1)
        memory = self.layer_norm(memory)
        gender_memory = target_gender_emb.unsqueeze(1).repeat(1, seq_len, 1)
        decoded = self.decoder(memory, gender_memory)
        output = self.output(decoded)
        return output

class GenderTransferVAE(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, num_genders=NUM_GENDERS, latent_dim=LATENT_DIM):
        super().__init__()
        self.gender_conditioner = SimpleGenderConditioner(num_genders, output_dim=EMBED_DIM)
        self.post_encoder = PostEncoder(vocab_size, embed_dim=EMBED_DIM)
        self.fc_mu = nn.Linear(EMBED_DIM * 2, latent_dim)
        self.fc_logvar = nn.Linear(EMBED_DIM * 2, latent_dim)
        self.decoder = GenderAwareDecoder(vocab_size, latent_dim, hidden_dim=HIDDEN_DIM)

    def forward(self, context_post, context_gender, target_gender):
        context_gender_emb, target_gender_emb = self.gender_conditioner(context_gender, target_gender)
        post_emb = self.post_encoder(context_post)
        combined = torch.cat([context_gender_emb, post_emb], dim=-1)
        mu = self.fc_mu(combined)
        logvar = self.fc_logvar(combined)
        z = reparameterize(mu, logvar)
        reconstructed = self.decoder(z, target_gender_emb)
        return reconstructed, mu, logvar

# ==================== DATASET ====================
class GenderDataset(Dataset):
    def __init__(self, texts, context_genders, target_genders, tokenizer, gender2id, max_len=MAX_LENGTH):
        self.texts = texts
        self.context_genders = context_genders
        self.target_genders = target_genders
        self.tokenizer = tokenizer
        self.gender2id = gender2id
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        context_gender = self.context_genders[idx]
        target_gender = self.target_genders[idx]

        context_id = torch.tensor(self.gender2id[context_gender], dtype=torch.long)
        target_id = torch.tensor(self.gender2id[target_gender], dtype=torch.long)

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
def vae_loss(reconstructed, original, mu, logvar, kl_weight=0.1):
    recon_loss = F.cross_entropy(
        reconstructed.view(-1, reconstructed.size(-1)),
        original.view(-1),
        ignore_index=tokenizer.pad_token_id
    )
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kl_weight * kl  # Lower KL weight for gender conditioning

def generate_text(model, context_text, context_gender, target_gender, gender2id, max_length=MAX_LENGTH, temperature=TEMPERATURE):
    model.eval()
    context_id = torch.tensor([gender2id[context_gender]], dtype=torch.long).to(device)
    target_id = torch.tensor([gender2id[target_gender]], dtype=torch.long).to(device)

    enc = tokenizer(context_text, return_tensors="pt", truncation=True, max_length=max_length)
    context_tokens = enc["input_ids"].to(device)

    with torch.no_grad():
        # FIX: Check if model is wrapped with DataParallel
        if hasattr(model, 'module'):
            # Using DataParallel (multiple GPUs)
            gender_conditioner = model.module.gender_conditioner
            post_encoder = model.module.post_encoder
            fc_mu = model.module.fc_mu
            fc_logvar = model.module.fc_logvar
            decoder = model.module.decoder
        else:
            # Single GPU
            gender_conditioner = model.gender_conditioner
            post_encoder = model.post_encoder
            fc_mu = model.fc_mu
            fc_logvar = model.fc_logvar
            decoder = model.decoder

        # Use the correct reference
        _, target_emb = gender_conditioner(context_id, target_id)
        post_emb = post_encoder(context_tokens)
        combined = torch.cat([target_emb, post_emb], dim=-1)
        mu = fc_mu(combined)
        logvar = fc_logvar(combined)
        z = reparameterize(mu, logvar)

        batch_size, seq_len = z.size(0), max_length
        memory = decoder.latent_to_embed(z).unsqueeze(1).repeat(1, seq_len, 1)
        gender_memory = target_emb.unsqueeze(1).repeat(1, seq_len, 1)

        input_ids = torch.tensor([[tokenizer.bos_token_id]], dtype=torch.long).to(device)
        generated = input_ids

        for _ in range(max_length - 1):
            decoded = decoder.decoder(memory[:, :generated.size(1), :], gender_memory[:, :generated.size(1), :])
            next_token_logits = decoder.output(decoded[:, -1, :]) / temperature
            next_token_probs = F.softmax(next_token_logits, dim=-1)
            next_token_id = torch.multinomial(next_token_probs, num_samples=1)

            if next_token_id.item() == tokenizer.eos_token_id:
                break
            generated = torch.cat([generated, next_token_id], dim=1)

    return tokenizer.decode(generated[0].cpu().numpy(), skip_special_tokens=True)
# ==================== DATA LOADING ====================
def load_data_from_df():
    df = pd.read_csv('annotations.csv')
    df = df.dropna(subset=["post_text", "op_gender"])
    
    # Clean and standardize gender labels
    df["op_gender"] = df["op_gender"].str.upper().str.strip()
    df = df[df["op_gender"].isin(["M", "W"])]  # Keep only M/W
    
    texts = df["post_text"].tolist()
    genders = df["op_gender"].tolist()
    return texts, genders

texts, genders = load_data_from_df()
print(f"Found {len(texts)} samples across {len(set(genders))} genders: {set(genders)}")

# Create gender mappings
gender2id = {"M": 0, "W": 1}
id2gender = {0: "M", 1: "W"}

# Create target genders (always flip gender)
target_genders = []
for context_gender in genders:
    target_gender = "W" if context_gender == "M" else "M"
    target_genders.append(target_gender)

train_texts, test_texts, train_context, test_context, train_target, test_target = train_test_split(
    texts, genders, target_genders, test_size=0.2, random_state=42, stratify=genders
)

train_dataset = GenderDataset(train_texts, train_context, train_target, tokenizer, gender2id)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)

val_dataset = GenderDataset(test_texts, test_context, test_target, tokenizer, gender2id)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

# ==================== MODEL & OPTIMIZER ====================
model = GenderTransferVAE(vocab_size=tokenizer.vocab_size, num_genders=NUM_GENDERS)
if num_gpus > 1:
    model = nn.DataParallel(model)
model = model.to(device)

optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

# ==================== TRAINING LOOP ====================
print("Starting gender-conditioned training...")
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
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        
        batch_time = (time.time() - batch_start_time) * 1000
        tokens_processed = text_input.numel()
        tokens_per_sec = tokens_processed / (batch_time / 1000) if batch_time > 0 else 0
        
        total_train_loss += loss.item()
        global_step += 1
        
        if batch_idx % 50 == 0:  # More frequent logging
            print(f"step {global_step} | loss: {loss.item():.6f} | lr: {scheduler.get_last_lr()[0]:.4e} | dt: {batch_time:.2f}ms")

    avg_train_loss = total_train_loss / len(train_loader)
    scheduler.step()
    
    # Generate samples every epoch for gender analysis
    model.eval()
    total_val_loss = 0
    
    with torch.no_grad():
        for text_input_val, context_id_val, target_id_val in val_loader:
            text_input_val = text_input_val.to(device, non_blocking=True)
            context_id_val = context_id_val.to(device, non_blocking=True)
            target_id_val = target_id_val.to(device, non_blocking=True)
            reconstructed_val, mu_val, logvar_val = model(text_input_val, context_id_val, target_id_val)
            val_loss = vae_loss(reconstructed_val, text_input_val, mu_val, logvar_val)
            total_val_loss += val_loss.item()

    avg_val_loss = total_val_loss / len(val_loader)
    epoch_time = (time.time() - epoch_start_time) * 1000

    print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
    print(f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Time: {epoch_time:.2f}ms")

    # Gender transfer examples
    print("\n--- Gender Transfer Examples ---")
    test_indices = random.sample(range(len(test_texts)), min(3, len(test_texts)))
    for idx in test_indices:
        context_text = test_texts[idx][:100] + "..." if len(test_texts[idx]) > 100 else test_texts[idx]
        context_gender = test_context[idx]
        target_gender = test_target[idx]
        generated = generate_text(model, test_texts[idx], context_gender, target_gender, gender2id)
        print(f"Original ({context_gender}): {context_text}")
        print(f"Generated ({target_gender}): {generated}")
        print("-" * 80)

print("Gender-conditioned training completed!")