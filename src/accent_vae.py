
import io
import os

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn


MODEL_PATH = "results/vae/vae_model.pth"

DEVICE = (
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)


class VAE(nn.Module):

    def __init__(
        self,
        input_dim=4000,
        hidden_dim=128,
        latent_dim=16
    ):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )

    def forward(self, x):
        encoded = self.encoder(x)

        mu = self.fc_mu(encoded)
        logvar = self.fc_logvar(encoded)

        z = mu + torch.randn_like(mu) * torch.exp(
            0.5 * logvar
        )

        reconstructed = self.decoder(z)

        return reconstructed, mu, logvar


_model = None
_scaler_mean = None
_scaler_scale = None


def load_vae():

    global _model, _scaler_mean, _scaler_scale

    if _model is None:

        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Trained VAE not found: {MODEL_PATH}"
            )

        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=False
        )

        _model = VAE(
            input_dim=checkpoint["max_frames"] *
                      checkpoint["n_mfcc"],
            latent_dim=checkpoint["latent_dim"]
        )

        _model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        _model.to(DEVICE)
        _model.eval()

        _scaler_mean = checkpoint["scaler_mean"]
        _scaler_scale = checkpoint["scaler_scale"]

    return _model


def extract_speech_representation(audio_bytes):

    model = load_vae()

    audio, sample_rate = sf.read(
        io.BytesIO(audio_bytes)
    )

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    audio = audio.astype(np.float32)

    if sample_rate != 16000:
        audio = librosa.resample(
            audio,
            orig_sr=sample_rate,
            target_sr=16000
        )

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=16000,
        n_mfcc=40
    )

    max_frames = 100

    if mfcc.shape[1] < max_frames:
        mfcc = np.pad(
            mfcc,
            ((0, 0), (0, max_frames - mfcc.shape[1]))
        )
    else:
        mfcc = mfcc[:, :max_frames]

    features = mfcc.T

    features = (
        features - _scaler_mean
    ) / np.where(_scaler_scale == 0, 1, _scaler_scale)

    features = np.nan_to_num(features)

    features = features.reshape(1, -1)

    tensor = torch.tensor(
        features,
        dtype=torch.float32,
        device=DEVICE
    )

    with torch.no_grad():
        _, mu, _ = model(tensor)

    return mu.cpu().numpy()[0]
