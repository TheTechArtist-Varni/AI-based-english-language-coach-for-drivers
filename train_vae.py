
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import librosa

from datasets import load_from_disk
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

# -----------------------------------
# CONFIGURATION
# -----------------------------------

DATASET_PATH = "data/raw/fleurs"
OUTPUT_DIR = "results/vae"

LANGUAGES = ["hindi", "malayalam", "urdu", "arabic"]

SAMPLES_PER_LANGUAGE = 150
N_MFCC = 40
MAX_FRAMES = 100

LATENT_DIM = 16
HIDDEN_DIM = 128
EPOCHS = 30
BATCH_SIZE = 32
LEARNING_RATE = 0.001

device = "mps" if torch.backends.mps.is_available() else "cpu"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Training device:", device)

# -----------------------------------
# AUDIO FEATURE EXTRACTION
# -----------------------------------

def extract_features(audio_array, sampling_rate):

    audio_array = np.asarray(audio_array, dtype=np.float32)

    mfcc = librosa.feature.mfcc(
        y=audio_array,
        sr=sampling_rate,
        n_mfcc=N_MFCC
    )

    # Keep a fixed number of frames
    if mfcc.shape[1] < MAX_FRAMES:
        mfcc = np.pad(
            mfcc,
            ((0, 0), (0, MAX_FRAMES - mfcc.shape[1]))
        )
    else:
        mfcc = mfcc[:, :MAX_FRAMES]

    return mfcc.T


# -----------------------------------
# LOAD FLEURS DATA
# -----------------------------------

features = []
labels = []

print("\nExtracting audio features...")

for language in LANGUAGES:

    print("\nProcessing:", language)

    path = os.path.join(DATASET_PATH, language)

    dataset = load_from_disk(path)

    for index, sample in enumerate(dataset.select(
        range(min(SAMPLES_PER_LANGUAGE, len(dataset)))
    )):

        try:
            audio = sample["audio"]

            feature = extract_features(
                audio["array"],
                audio["sampling_rate"]
            )

            features.append(feature)

            # Language labels are for evaluation only.
            labels.append(language)

            print(
                f"{language}: "
                f"{index + 1}/{SAMPLES_PER_LANGUAGE}",
                end="\r"
            )

        except Exception as error:
            print(f"\nSkipped sample: {error}")

print("\nFeature extraction completed!")

# Shape: samples x frames x MFCC coefficients
X = np.array(features, dtype=np.float32)
y = np.array(labels)

print("Feature shape:", X.shape)

# -----------------------------------
# NORMALIZE FEATURES
# -----------------------------------

scaler = StandardScaler()

original_shape = X.shape

X = scaler.fit_transform(
    X.reshape(-1, N_MFCC)
).reshape(original_shape)

X = np.nan_to_num(X)

# Flatten for the VAE
X = X.reshape(X.shape[0], -1)

X_tensor = torch.tensor(X, dtype=torch.float32)

dataset = TensorDataset(X_tensor)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

# -----------------------------------
# VARIATIONAL AUTOENCODER
# -----------------------------------

class VAE(nn.Module):

    def __init__(self):

        super().__init__()

        input_dim = MAX_FRAMES * N_MFCC

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.ReLU()
        )

        self.fc_mu = nn.Linear(HIDDEN_DIM, LATENT_DIM)
        self.fc_logvar = nn.Linear(HIDDEN_DIM, LATENT_DIM)

        self.decoder = nn.Sequential(
            nn.Linear(LATENT_DIM, HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM, input_dim)
        )

    def reparameterize(self, mu, logvar):

        std = torch.exp(0.5 * logvar)

        epsilon = torch.randn_like(std)

        return mu + epsilon * std

    def forward(self, x):

        encoded = self.encoder(x)

        mu = self.fc_mu(encoded)
        logvar = self.fc_logvar(encoded)

        z = self.reparameterize(mu, logvar)

        reconstructed = self.decoder(z)

        return reconstructed, mu, logvar


# -----------------------------------
# VAE LOSS
# -----------------------------------

def vae_loss(reconstructed, original, mu, logvar):

    reconstruction_loss = nn.functional.mse_loss(
        reconstructed,
        original,
        reduction="mean"
    )

    kl_divergence = -0.5 * torch.mean(
        1 + logvar - mu.pow(2) - logvar.exp()
    )

    return reconstruction_loss + kl_divergence


# -----------------------------------
# TRAINING
# -----------------------------------

model = VAE().to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("\nStarting VAE training...")

history = []

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0

    for (batch,) in loader:

        batch = batch.to(device)

        optimizer.zero_grad()

        reconstructed, mu, logvar = model(batch)

        loss = vae_loss(
            reconstructed,
            batch,
            mu,
            logvar
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * len(batch)

    average_loss = total_loss / len(dataset)

    history.append({
        "Epoch": epoch + 1,
        "Loss": average_loss
    })

    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"| Loss: {average_loss:.6f}"
    )

# -----------------------------------
# SAVE MODEL AND FEATURES
# -----------------------------------

model_path = os.path.join(
    OUTPUT_DIR,
    "vae_model.pth"
)

torch.save({
    "model_state_dict": model.state_dict(),
    "scaler_mean": scaler.mean_,
    "scaler_scale": scaler.scale_,
    "latent_dim": LATENT_DIM,
    "n_mfcc": N_MFCC,
    "max_frames": MAX_FRAMES
}, model_path)

pd.DataFrame(history).to_csv(
    os.path.join(OUTPUT_DIR, "vae_training_loss.csv"),
    index=False
)

# -----------------------------------
# EXTRACT LATENT REPRESENTATIONS
# -----------------------------------

model.eval()

with torch.no_grad():

    _, latent_mu, _ = model(
        X_tensor.to(device)
    )

    latent_features = latent_mu.cpu().numpy()

latent_df = pd.DataFrame(latent_features)

latent_df["Language"] = y

latent_df.to_csv(
    os.path.join(OUTPUT_DIR, "vae_latent_features.csv"),
    index=False
)

print("\nVAE training completed!")
print("Model saved:", model_path)
print("Latent features saved!")
print("Training loss saved!")
#python train_vae.py