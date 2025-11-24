import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
import numpy as np
import matplotlib.pyplot as plt

# Configuration
CONFIG = {
    'csv_path': 'dep.csv',
    'text_column': 'selftext',
    'label_column': 'subreddit',
    'minority_class': 'Egypt',
    'batch_size': 32,
    'latent_dim': 64,
    'learning_rate': 1e-3,
    'epochs': 100,
    'generation_interval': 10,  # Generate every 10 epochs
    'num_generation_examples': 5,  # Number of examples to generate each time
    'device': 'cuda' if torch.cuda.is_available() else 'cpu'
}

class TextVAE(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(128, latent_dim)
        self.fc_logvar = nn.Linear(128, latent_dim)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, input_dim)
        )
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x):
        h = self.encoder(x)
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar
    
    def generate(self, num_samples):
        """Generate samples from random noise"""
        with torch.no_grad():
            z = torch.randn(num_samples, self.fc_mu.out_features).to(next(self.parameters()).device)
            return self.decoder(z)

def load_and_prepare_data():
    """Load CSV and extract minority class texts"""
    df = pd.read_csv(CONFIG['csv_path'])
    minority_texts = df[df[CONFIG['label_column']] == CONFIG['minority_class']][CONFIG['text_column']].tolist()
    print(f"Found {len(minority_texts)} samples from {CONFIG['minority_class']}")
    return minority_texts

def encode_texts(texts):
    """Convert texts to sentence embeddings"""
    encoder = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = encoder.encode(texts, show_progress_bar=True)
    return embeddings, encoder

def find_nearest_texts(embeddings, original_embeddings, original_texts, top_k=1):
    """Find closest original texts to generated embeddings"""
    from sklearn.metrics.pairwise import cosine_similarity
    similarities = cosine_similarity(embeddings, original_embeddings)
    nearest_texts = []
    
    for i in range(len(embeddings)):
        best_idx = similarities[i].argmax()
        nearest_texts.append(original_texts[best_idx])
    
    return nearest_texts

def generate_and_display(model, original_texts, original_embeddings, text_encoder, epoch):
    """Generate samples and display progress"""
    model.eval()
    with torch.no_grad():
        # Generate new samples
        generated_embeddings = model.generate(CONFIG['num_generation_examples'])
        generated_embeddings_np = generated_embeddings.cpu().numpy()
        
        # Find nearest original texts
        nearest_texts = find_nearest_texts(
            generated_embeddings_np, original_embeddings, original_texts
        )
        
        print(f"\n--- Generated samples at epoch {epoch} ---")
        for i, text in enumerate(nearest_texts):
            print(f"Sample {i+1}: {text[:150]}...")  # Show first 150 chars
        print("---" + "-" * 40 + "\n")
    
    model.train()
    return generated_embeddings_np

def train_vae(model, train_loader, original_texts, original_embeddings, text_encoder):
    """Train the VAE model with periodic generation"""
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['learning_rate'])
    
    # Store training history
    training_history = {
        'loss': [],
        'recon_loss': [],
        'kl_loss': [],
        'generated_samples': []
    }
    
    for epoch in range(CONFIG['epochs']):
        total_loss = 0
        total_recon = 0
        total_kl = 0
        
        for batch in train_loader:
            batch = batch[0].to(CONFIG['device'])
            optimizer.zero_grad()
            
            recon_batch, mu, logvar = model(batch)
            
            # VAE loss
            recon_loss = nn.MSELoss()(recon_batch, batch)
            kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            loss = recon_loss + 0.1 * kl_loss
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_kl += kl_loss.item()
        
        avg_loss = total_loss / len(train_loader)
        avg_recon = total_recon / len(train_loader)
        avg_kl = total_kl / len(train_loader)
        
        training_history['loss'].append(avg_loss)
        training_history['recon_loss'].append(avg_recon)
        training_history['kl_loss'].append(avg_kl)
        
        # Generate samples at intervals
        if (epoch + 1) % CONFIG['generation_interval'] == 0:
            generated = generate_and_display(
                model, original_texts, original_embeddings, text_encoder, epoch + 1
            )
            training_history['generated_samples'].append({
                'epoch': epoch + 1,
                'embeddings': generated
            })
        
        if (epoch + 1) % 20 == 0:
            print(f'Epoch {epoch+1}/{CONFIG["epochs"]}, Loss: {avg_loss:.4f}, '
                  f'Recon: {avg_recon:.4f}, KL: {avg_kl:.4f}')
    
    return training_history

def plot_training_history(history):
    """Plot training metrics"""
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 3, 1)
    plt.plot(history['loss'])
    plt.title('Total Loss')
    plt.xlabel('Epoch')
    
    plt.subplot(1, 3, 2)
    plt.plot(history['recon_loss'])
    plt.title('Reconstruction Loss')
    plt.xlabel('Epoch')
    
    plt.subplot(1, 3, 3)
    plt.plot(history['kl_loss'])
    plt.title('KL Loss')
    plt.xlabel('Epoch')
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.show()

def main():
    # Step 1: Load and prepare minority class data
    print("Loading minority class data...")
    minority_texts = load_and_prepare_data()
    
    # Step 2: Convert texts to embeddings
    print("Encoding texts...")
    embeddings, text_encoder = encode_texts(minority_texts)
    
    # Step 3: Prepare training data
    X_train, X_val = train_test_split(embeddings, test_size=0.1, random_state=42)
    train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32))
    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True)
    
    # Step 4: Initialize and train VAE
    print("Initializing VAE...")
    model = TextVAE(input_dim=embeddings.shape[1], latent_dim=CONFIG['latent_dim']).to(CONFIG['device'])
    
    print("Training VAE with periodic generation...")
    history = train_vae(model, train_loader, minority_texts, embeddings, text_encoder)
    
    # Step 5: Final generation and saving
    print("Final generation...")
    final_generated = generate_and_display(
        model, minority_texts, embeddings, text_encoder, CONFIG['epochs']
    )
    
    # Save everything
    np.save('synthetic_embeddings.npy', final_generated)
    torch.save(model.state_dict(), 'vae_model.pth')
    
    # Plot training history
    plot_training_history(history)
    
    print("Training complete! Check the generated samples above.")

if __name__ == "__main__":
    main()
