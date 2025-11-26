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
VOCAB_SIZE = 50257
EMBED_DIM = 768   # Reduced further for single class
NUM_HEADS = 12     # Reduced
NUM_LAYERS = 12    # Reduced
HIDDEN_DIM = 2048 # Reduced
LATENT_DIM = 1024  # Reduced

# Training - simplified for single class
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
NUM_EPOCHS = 50
DROPOUT_RATE = 0.1
GRAD_CLIP = 1.0

# Generation
MAX_LENGTH = 80
TEMPERATURE = 0.8
GEN_INTERVAL = 2

# ==================== DEVICE CONFIG ====================
device = torch.device('cuda:3' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ==================== TOKENIZER ====================
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

# ==================== SIMPLIFIED MODEL ====================
class PostEncoder(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, embed_dim=EMBED_DIM):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.layer_norm = nn.LayerNorm(embed_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=NUM_HEADS,
            dim_feedforward=HIDDEN_DIM,
            dropout=DROPOUT_RATE,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=NUM_LAYERS)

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

class PostDecoder(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, latent_dim=LATENT_DIM):
        super().__init__()
        self.latent_to_hidden = nn.Linear(latent_dim, HIDDEN_DIM)
        self.hidden_to_embed = nn.Linear(HIDDEN_DIM, EMBED_DIM)
        self.layer_norm = nn.LayerNorm(EMBED_DIM)
        
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=EMBED_DIM,
            nhead=NUM_HEADS,
            dim_feedforward=HIDDEN_DIM,
            dropout=DROPOUT_RATE,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=NUM_LAYERS)
        self.output = nn.Linear(EMBED_DIM, vocab_size)

    def forward(self, z):
        batch_size, seq_len = z.size(0), MAX_LENGTH
        # Project latent to embedding space
        hidden = F.relu(self.latent_to_hidden(z))
        memory = self.hidden_to_embed(hidden)
        memory = memory.unsqueeze(1).repeat(1, seq_len, 1)
        memory = self.layer_norm(memory)
        
        # Self-attention decoding
        decoded = self.decoder(memory, memory)
        output = self.output(decoded)
        return output

class FemaleVAE(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, latent_dim=LATENT_DIM):
        super().__init__()
        self.post_encoder = PostEncoder(vocab_size, embed_dim=EMBED_DIM)
        self.fc_mu = nn.Linear(EMBED_DIM, latent_dim)
        self.fc_logvar = nn.Linear(EMBED_DIM, latent_dim)
        self.decoder = PostDecoder(vocab_size, latent_dim)

    def forward(self, post_tokens):
        post_emb = self.post_encoder(post_tokens)
        mu = self.fc_mu(post_emb)
        logvar = self.fc_logvar(post_emb)
        z = reparameterize(mu, logvar)
        reconstructed = self.decoder(z)
        return reconstructed, mu, logvar

# ==================== SIMPLIFIED DATASET ====================
class FemaleDataset(Dataset):
    def __init__(self, texts, tokenizer, max_len=MAX_LENGTH):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        enc = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        text_ids = enc["input_ids"].squeeze(0)
        return text_ids

# ==================== LOSS FUNCTION ====================
def vae_loss(reconstructed, original, mu, logvar, kl_weight=0.1):
    recon_loss = F.cross_entropy(
        reconstructed.view(-1, reconstructed.size(-1)),
        original.view(-1),
        ignore_index=tokenizer.pad_token_id
    )
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kl_weight * kl

# ==================== GENERATION ====================
def generate_from_latent(model, num_samples=5, max_length=MAX_LENGTH, temperature=0.8):
    model.eval()
    generated_texts = []
    
    with torch.no_grad():
        # Sample random latent vectors
        z = torch.randn(num_samples, LATENT_DIM).to(device)
        
        # Start with BOS token for all samples
        input_ids = torch.tensor([[tokenizer.bos_token_id]] * num_samples).to(device)
        
        for step in range(max_length):
            # Get decoder output for current sequence
            reconstructed = model.decoder(z)  # This gives [batch, seq_len, vocab_size]
            
            # Get logits for the next token position
            if step < reconstructed.size(1):
                next_token_logits = reconstructed[:, step, :] / temperature
            else:
                # If we've exceeded precomputed length, use the last position
                next_token_logits = reconstructed[:, -1, :] / temperature
            
            # Sample next token
            next_token_probs = F.softmax(next_token_logits, dim=-1)
            next_token_ids = torch.multinomial(next_token_probs, num_samples=1)
            
            # Append to sequence
            input_ids = torch.cat([input_ids, next_token_ids], dim=1)
            
            # Stop if all sequences generated EOS
            if (next_token_ids == tokenizer.eos_token_id).all():
                break
        
        # Decode all sequences
        for i in range(num_samples):
            # Remove BOS token and decode
            token_ids = input_ids[i][1:]  # Remove BOS
            # Remove tokens after EOS if present
            eos_positions = (token_ids == tokenizer.eos_token_id).nonzero()
            if len(eos_positions) > 0:
                token_ids = token_ids[:eos_positions[0]]
            
            text = tokenizer.decode(token_ids.cpu().numpy(), skip_special_tokens=True)
            generated_texts.append(text)
    
    return generated_texts

def generate_from_example(model, example_text, num_variations=3, temperature=0.8):
    """Generate variations of an existing female text"""
    model.eval()
    
    # Encode the example
    enc = tokenizer(example_text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH)
    example_tokens = enc["input_ids"].to(device)
    
    with torch.no_grad():
        # Get latent representation
        post_emb = model.post_encoder(example_tokens)
        mu = model.fc_mu(post_emb)
        
        generated_texts = []
        for i in range(num_variations):
            # Add noise to create variation
            z = mu + torch.randn_like(mu) * 0.3  # Reduced noise for better quality
            
            # Start generation with BOS
            input_ids = torch.tensor([[tokenizer.bos_token_id]]).to(device)
            
            for step in range(MAX_LENGTH):
                reconstructed = model.decoder(z)
                
                if step < reconstructed.size(1):
                    next_token_logits = reconstructed[:, step, :] / temperature
                else:
                    next_token_logits = reconstructed[:, -1, :] / temperature
                
                next_token_probs = F.softmax(next_token_logits, dim=-1)
                next_token_id = torch.multinomial(next_token_probs, num_samples=1)
                
                input_ids = torch.cat([input_ids, next_token_id], dim=1)
                
                if next_token_id.item() == tokenizer.eos_token_id:
                    break
            
            # Decode
            token_ids = input_ids[0][1:]  # Remove BOS
            eos_positions = (token_ids == tokenizer.eos_token_id).nonzero()
            if len(eos_positions) > 0:
                token_ids = token_ids[:eos_positions[0]]
            
            text = tokenizer.decode(token_ids.cpu().numpy(), skip_special_tokens=True)
            generated_texts.append(text)
    
    return generated_texts
# ==================== DATA LOADING ====================
def load_female_data():
    df = pd.read_csv('dep.csv')
    df = df.dropna(subset=["selftext", "subreddit"])
    
    # Clean and keep ONLY female samples
    df["subreddit"] = df["subreddit"].str.upper().str.strip()
    female_df = df[df["subreddit"] == "CAIRO"]  # Only females
    
    texts = female_df["selftext"].tolist()
    print(f"Found {len(texts)} female samples")
    
    return texts

# Load only female data
female_texts = load_female_data()

# Split data
train_texts, val_texts = train_test_split(
    female_texts, test_size=0.2, random_state=42
)

train_dataset = FemaleDataset(train_texts, tokenizer)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)

val_dataset = FemaleDataset(val_texts, tokenizer)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

# ==================== MODEL & OPTIMIZER ====================
model = FemaleVAE(vocab_size=tokenizer.vocab_size).to(device)
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

# ==================== TRAINING LOOP ====================
print("Starting female-only VAE training...")

for epoch in range(NUM_EPOCHS):
    model.train()
    total_train_loss = 0
    epoch_start_time = time.time()
    
    for batch_idx, text_input in enumerate(train_loader):
        text_input = text_input.to(device, non_blocking=True)
        
        optimizer.zero_grad()
        reconstructed, mu, logvar = model(text_input)
        loss = vae_loss(reconstructed, text_input, mu, logvar)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        
        total_train_loss += loss.item()
        
        if batch_idx % 20 == 0:
            print(f"Epoch {epoch+1} | Batch {batch_idx} | Loss: {loss.item():.4f}")

    avg_train_loss = total_train_loss / len(train_loader)
    scheduler.step()
    
    # Validation
    model.eval()
    total_val_loss = 0
    with torch.no_grad():
        for text_input_val in val_loader:
            text_input_val = text_input_val.to(device, non_blocking=True)
            reconstructed_val, mu_val, logvar_val = model(text_input_val)
            val_loss = vae_loss(reconstructed_val, text_input_val, mu_val, logvar_val)
            total_val_loss += val_loss.item()

    avg_val_loss = total_val_loss / len(val_loader)
    epoch_time = time.time() - epoch_start_time

    print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
    print(f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Time: {epoch_time:.2f}s")

    # Generate samples
    if (epoch + 1) % GEN_INTERVAL == 0:
        print("\n--- Generated Female Samples ---")
        
        # Generate from random latent space
        random_samples = generate_from_latent(model, num_samples=3)
        for i, text in enumerate(random_samples):
            print(f"Random Sample {i+1}: {text}")
        
        # Generate variations of real examples
        if len(val_texts) > 0:
            example_text = val_texts[0][:100] + "..." if len(val_texts[0]) > 100 else val_texts[0]
            variations = generate_from_example(model, val_texts[0], num_variations=2)
            print(f"\nOriginal: {example_text}")
            for j, var_text in enumerate(variations):
                print(f"Variation {j+1}: {var_text}")
        
        print("-" * 80)

print("Female-only VAE training completed!")