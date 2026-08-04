from typing import Literal
import librosa

import librosa
import numpy as np
import torchaudio
import torch
from torch import Tensor, nn


class PowerToDB(nn.Module):
    def __init__(self, ref=1.0, amin=1e-10, top_db=80.0):
        super(PowerToDB, self).__init__()
        # Initialize parameters
        self.ref = ref
        self.amin = amin
        self.top_db = top_db

    def forward(self, S):
        # Convert S to a PyTorch tensor if it is not already
        S = torch.as_tensor(S, dtype=torch.float32)

        if self.amin <= 0:
            raise ValueError("amin must be strictly positive")

        if torch.is_complex(S):
            # warnings.warn(
            #     "power_to_db was called on complex input so phase "
            #     "information will be discarded. To suppress this warning, "
            #     "call power_to_db(S.abs()**2) instead.",
            #     stacklevel=2,
            # )
            magnitude = S.abs()
        else:
            magnitude = S

        # Check if ref is a callable function or a scalar
        if callable(self.ref):
            ref_value = self.ref(magnitude)
        else:
            ref_value = torch.abs(torch.tensor(self.ref, dtype=S.dtype))

        # Compute the log spectrogram
        log_spec = 10.0 * torch.log10(
            torch.maximum(magnitude, torch.tensor(self.amin, device=magnitude.device))
        )
        log_spec -= 10.0 * torch.log10(
            torch.maximum(ref_value, torch.tensor(self.amin, device=magnitude.device))
        )

        # Apply top_db threshold if necessary
        if self.top_db is not None:
            if self.top_db < 0:
                raise ValueError("top_db must be non-negative")
            log_spec = torch.maximum(log_spec, log_spec.max() - self.top_db)

        return log_spec

def convert_to_spectrogram(
    audio: Tensor | np.ndarray,
    n_fft: int = 1024,
    hop_length: int = 320,
    power: int = 2.0,
    conversion_type: Literal["birdset", "epic"] = "birdset",
) -> np.ndarray:

    match conversion_type:
        case "birdset":
            if isinstance(audio, np.ndarray):
                audio = torch.from_numpy(audio)
            power_spectrogram = torchaudio.transforms.Spectrogram(
                n_fft=n_fft,
                hop_length=hop_length,
                power=power
            )(audio)
            db_spectrogram = PowerToDB()(power_spectrogram)
            return db_spectrogram.numpy()
        case "epic":
            return convert_to_spectrogram_epic(audio, n_fft, hop_length)
        case _:
            raise ValueError(f"Invalid conversion type: {conversion_type}")


def convert_to_spectrogram_epic(
    audio: Tensor | np.ndarray,
    n_fft: int = 512,
    hop_length: int = 160,
) -> np.ndarray:
    if isinstance(audio, Tensor):
        audio = audio.detach().cpu().numpy()

    # Ensure audio is 1D (mono)
    if audio.ndim == 2 and audio.shape[0] == 1:
        audio = audio[0]
    elif audio.ndim > 1:
        raise ValueError("Audio input must be mono (1D or shape (1, N)).")

    # Compute linear spectrogram (magnitude)
    stft = librosa.stft(
        y=audio,
        n_fft=n_fft,
        hop_length=hop_length,
        window="hann",
        center=True,
        pad_mode="reflect"
    )
    magnitude = np.abs(stft)

    # Convert to dB scale
    spec_db = librosa.amplitude_to_db(magnitude, ref=np.max)
    return spec_db



class MFCC(nn.Module):
    def __init__(
        self, 
        sampling_rate: int,
        win_length: int,
        hop_length: int,
        n_mfcc: int,
        n_fft: int,
        device: str = "cuda",
    ):
        super().__init__()
        self.n_mfcc = n_mfcc
        self.mfcc_fn =  torchaudio.transforms.MFCC(
            sample_rate=sampling_rate,
            n_mfcc=n_mfcc,
            melkwargs={
                "n_fft": n_fft,
                "win_length": win_length,
                "hop_length": hop_length,
            },
        ).to(device)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim < 4:
            x = x.unsqueeze(1)  # (bs, 1, n_lfcc, frames)
        return self.mfcc_fn(x)

    @property
    def output_dim(self) -> int:
        return self.n_mfcc
