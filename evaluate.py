import argparse
import os
import gc
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import librosa
import numpy as np
import torch
import yaml
import wandb
import torchmetrics
import matplotlib.pyplot as plt
from torchmetrics import AUROC
from torchmetrics.classification.average_precision import MultilabelAveragePrecision
from scipy.optimize import brentq
from scipy.interpolate import interp1d
from sklearn.metrics import roc_curve
from tqdm import tqdm

from main_audio import get_dataloader
from apex.math_utils import parametrize_invertible
from apex.models import get_modified_head, load_model, model_list
from apex.prototype_utils import (
    generate_prototypes,
    get_image_prototypes,
    topk_active_channels,
)
from apex.audio_vis import render_spectrogram_to_image
from apex.utils import set_seed

# --- Global Constants ---
SAMPLE_RATE = 32_000
N_MELS = 256
F_MIN = 0.0
F_MAX = 16000.0
AUDIO_DURATION = 5.0
BATCH_SIZE = 1
NUM_WORKERS = 1

# Filtering Modes
FilterMode = Literal["frequency", "time", "square", "time_and_frequency"]


class Top1Accuracy:
    """Computes Top-1 Accuracy for multi-label classification."""

    def __init__(self) -> None:
        self.correct: torch.Tensor = torch.tensor(0.0)
        self.total: torch.Tensor = torch.tensor(0.0)

    def update(self, preds: torch.Tensor, labels: torch.Tensor) -> None:
        """Updates the accuracy metric with new predictions and labels.

        Args:
            preds: Predicted logits or probabilities of shape (batch_size, num_classes).
            labels: Ground truth labels of shape (batch_size, num_classes).
        """

        _, topk_pred_indices = preds.topk(1, dim=1, largest=True, sorted=True)
        targets = labels.to(preds.device)
        no_call_targets = targets.sum(dim=1) == 0
        expanded_targets = targets.unsqueeze(1).expand(-1, 1, -1)
        correct_positive = expanded_targets.gather(
            2, topk_pred_indices.unsqueeze(-1)
        ).any(dim=1)
        self.correct += correct_positive.sum()
        self.total += targets.size(0) - no_call_targets.sum()

    def compute(self) -> float:
        """Computes the final accuracy.

        Returns:
            The Top-1 accuracy as a float.
        """
        return (self.correct / self.total).item() if self.total > 0 else 0.0


class cmAP(MultilabelAveragePrecision):
    """Computes Macro-averaged Multilabel Average Precision (cmAP)."""

    def __init__(
        self, num_labels: int, thresholds: Optional[Union[int, List[float]]] = None
    ) -> None:
        super().__init__(num_labels=num_labels, average="macro", thresholds=thresholds)

    def __call__(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Computes the cmAP for the given logits and labels.

        Args:
            logits: Predicted logits.
            labels: Ground truth labels.

        Returns:
            The macro-averaged cmAP.
        """
        macro_cmap = super().__call__(logits, labels)
        return macro_cmap
    
    
class EqualErrorRate(torchmetrics.Metric):
    def __init__(self):
        super().__init__()
        self.add_state("accumulated_predictions", default=torch.tensor([], dtype=torch.float32), dist_reduce_fx="cat")
        self.add_state("accumulated_labels", default=torch.tensor([], dtype=torch.float32), dist_reduce_fx="cat")

    def update(self, logits: torch.Tensor, labels: torch.Tensor):
        preds = torch.nn.functional.softmax(logits, dim=1)[:, 1].cpu()
        self.accumulated_predictions = torch.cat((self.accumulated_predictions, preds))
        self.accumulated_labels = torch.cat((self.accumulated_labels, labels[:, 1].cpu().to(torch.float32)))

    def compute(self) -> torch.Tensor:
        fpr, tpr, thresholds = roc_curve(
            self.accumulated_labels.numpy(), 
            self.accumulated_predictions.numpy()
        )
        eer = brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0)
        return torch.tensor(eer) * 100


def get_y_axis_frequencies(
    n_mels: int = N_MELS, f_min: float = F_MIN, f_max: float = F_MAX
) -> np.ndarray:
    """Returns the center frequencies (in Hz) for each index of the Mel spectrogram.

    Uses the HTK formula:
        Mel(f) = 2595 * log10(1 + f/700)
        f = 700 * (10^(Mel/2595) - 1)

    Args:
        n_mels: Number of Mel bands.
        f_min: Minimum frequency in Hz.
        f_max: Maximum frequency in Hz.

    Returns:
        Array of center frequencies in Hz.
    """
    m_min = 2595.0 * np.log10(1.0 + (f_min / 700.0))
    m_max = 2595.0 * np.log10(1.0 + (f_max / 700.0))
    m_pts = np.linspace(m_min, m_max, n_mels)
    f_pts = 700.0 * (10.0 ** (m_pts / 2595.0) - 1.0)
    return f_pts


def create_frequency_mask(
    n_fft_bins: int,
    freqs: np.ndarray,
    low_freq: float,
    high_freq: float,
    f_transition: float,
) -> np.ndarray:
    """Generates a soft frequency block mask (band-stop)."""
    f_mask = np.ones(n_fft_bins)
    f_mask[(freqs >= low_freq) & (freqs <= high_freq)] = 0

    if f_transition > 0:
        idx_low = (freqs >= (low_freq - f_transition)) & (freqs < low_freq)
        f_mask[idx_low] = 0.5 * (
            1
            + np.cos(
                np.pi * (freqs[idx_low] - (low_freq - f_transition)) / f_transition
            )
        )
        idx_high = (freqs > high_freq) & (freqs <= (high_freq + f_transition))
        f_mask[idx_high] = 0.5 * (
            1 - np.cos(np.pi * (freqs[idx_high] - high_freq) / f_transition)
        )
    return f_mask


def create_time_mask(
    n_samples: int,
    samplerate: int,
    start_time: float,
    end_time: float,
    t_transition: float,
) -> np.ndarray:
    """Generates a soft time selection mask."""
    t_mask = np.zeros(n_samples)
    start_idx = int(start_time * samplerate)
    end_idx = int(end_time * samplerate)
    fade_len = int(t_transition * samplerate)

    start_idx = np.clip(start_idx, 0, n_samples)
    end_idx = np.clip(end_idx, 0, n_samples)

    if end_idx > start_idx:
        t_mask[start_idx:end_idx] = 1.0
        if fade_len > 0 and (end_idx - start_idx) > (2 * fade_len):
            t_mask[start_idx : start_idx + fade_len] = np.linspace(0, 1, fade_len)
            t_mask[end_idx - fade_len : end_idx] = np.linspace(1, 0, fade_len)
    return t_mask


def apply_spectral_mask(data: np.ndarray, f_mask: np.ndarray) -> np.ndarray:
    """Applies a frequency mask to audio data using RFFT."""
    n = len(data)
    spectrum = np.fft.rfft(data)
    spectrum_filtered = spectrum * f_mask
    return np.fft.irfft(spectrum_filtered, n=n)


def advanced_soft_filter(
    data: np.ndarray,
    samplerate: int,
    freq_range: Tuple[int, int] = (100, 200),
    time_range: Tuple[float, float] = (2.0, 4.0),
    mode: FilterMode = "frequency",
    f_transition: float = 10.0,
    t_transition: float = 0.001,
) -> np.ndarray:
    """Applies advanced filtering to audio data in frequency and time domains."""
    low_freq_idx, high_freq_idx = freq_range
    freqs_mel = get_y_axis_frequencies(n_mels=N_MELS, f_min=F_MIN, f_max=F_MAX)
    low_freq = freqs_mel[low_freq_idx]
    high_freq = freqs_mel[high_freq_idx]
    start_time, end_time = time_range
    n = len(data)

    if mode in ["frequency", "square", "time_and_frequency"]:
        fft_freqs = np.fft.rfftfreq(n, d=1 / samplerate)
        f_mask = create_frequency_mask(
            len(fft_freqs), fft_freqs, low_freq, high_freq, f_transition
        )
        data_freq_blocked = apply_spectral_mask(data, f_mask)

    if mode in ["time", "square", "time_and_frequency"]:
        t_mask = create_time_mask(n, samplerate, start_time, end_time, t_transition)

    if mode == "frequency":
        return data_freq_blocked
    elif mode == "time":
        return data * (1.0 - t_mask)
    elif mode == "square":
        return (data * (1.0 - t_mask)) + (data_freq_blocked * t_mask)
    elif mode == "time_and_frequency":
        return data_freq_blocked * (1.0 - t_mask)
    else:
        raise ValueError(f"Unknown mode: {mode}")


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def setup_model_and_components(
    args: argparse.Namespace, config: Dict[str, Any], device: torch.device
) -> Tuple[torch.nn.Module, torch.nn.Module, torch.Tensor, torch.nn.Module, int]:
    """Loads and prepares models, invertible matrix, and classification head."""
    base_model, model, _, num_channels = load_model(
        model_name=args.model_name,
        device=device,
        custom_weights_path=args.model_path,
        num_classes=config["datasets"]["num_classes"],
    )
    base_model = base_model.to(device).eval()
    model = model.to(device).eval()

    u_path = os.path.join(args.output_path, "invertible.pt")
    u_matrix = parametrize_invertible(torch.load(u_path, weights_only=False).to(device))
    classification_head = get_modified_head(base_model, args.model_name, u_matrix)

    return base_model, model, u_matrix, classification_head, num_channels


def get_filtered_audio(
    audio_path: str,
    purity_type: str,
    coordinates: List[Any],
    original_size: Tuple[int, int],
    random: bool = False,
) -> np.ndarray:
    """Loads audio and applies filtering based on provided coordinates and purity type."""
    
    with open(audio_path, 'rb') as f:
        audio, sample_rate = librosa.load(f, sr=SAMPLE_RATE)
    original_x, original_y = original_size

    if purity_type == "frequency":
        _, y0, _, y1 = coordinates[0]
        y0, y1 = original_y - y1 - 1, original_y - y0 - 2
        if random:
            y_size = y1 - y0
            y0 = np.random.randint(0, original_y - y_size)
            y1 = y0 + y_size
        return advanced_soft_filter(
            audio, sample_rate, freq_range=(y0, y1), mode="frequency"
        )

    elif purity_type == "time":
        x0, _, x1, _ = coordinates[0]
        x0, x1 = x0 / (original_x - 1) * AUDIO_DURATION, x1 / (original_x - 1) * AUDIO_DURATION
        if random:
            x_size = x1 - x0
            x0 = np.random.uniform(0, AUDIO_DURATION - x_size)
            x1 = x0 + x_size
        return advanced_soft_filter(
            audio, sample_rate, time_range=(x0, x1), mode="time"
        )

    elif purity_type == "square":
        x0, y0, x1, y1 = coordinates[0]
        x0, x1 = x0 / (original_x - 1) * AUDIO_DURATION, x1 / (original_x - 1) * AUDIO_DURATION
        y0, y1 = original_y - y1 - 1, original_y - y0 - 2
        if random:
            x_size, y_size = x1 - x0, y1 - y0
            x0 = np.random.uniform(0, AUDIO_DURATION - x_size)
            x1 = x0 + x_size
            y0 = np.random.randint(0, original_y - y_size)
            y1 = y0 + y_size
        return advanced_soft_filter(
            audio, sample_rate, freq_range=(y0, y1), time_range=(x0, x1), mode="square"
        )

    elif purity_type == "time_and_frequency":
        x0, _, x1, _ = coordinates[0]
        x0, x1 = x0 / (original_x - 1) * AUDIO_DURATION, x1 / (original_x - 1) * AUDIO_DURATION
        _, y0, _, y1 = coordinates[1]
        y0, y1 = original_y - y1 - 1, original_y - y0 - 2
        if random:
            x_size, y_size = x1 - x0, y1 - y0
            x0 = np.random.uniform(0, AUDIO_DURATION - x_size)
            x1 = x0 + x_size
            y0 = np.random.randint(0, original_y - y_size)
            y1 = y0 + y_size
        return advanced_soft_filter(
            audio, sample_rate, freq_range=(y0, y1), time_range=(x0, x1), mode="time_and_frequency"
        )

    return audio


def run_evaluation(
    base_model: torch.nn.Module,
    model: torch.nn.Module,
    u_matrix: torch.Tensor,
    classification_head: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    config: Dict[str, Any],
    device: torch.device,
    random: bool = False,
    no_masking: bool = False
) -> Tuple[float, float, float]:
    """Orchestrates the evaluation loop and computes metrics."""
    top1_metric = Top1Accuracy()
    id_mapping = dataloader.dataset.id_mapping
    num_labels = len(id_mapping)
    cmap_metric = cmAP(num_labels=num_labels)
    auroc_metric = AUROC(task="multilabel", num_labels=num_labels, average="macro")
    eer_metric = EqualErrorRate()

    indices = list(id_mapping.values())
    purity_type = config["purity"]["purity_type"]
    purity_config = config["purity"]

    with torch.no_grad():
        for spectrogram, labels, _, audio_path, _ in tqdm(dataloader):
            spectrogram = spectrogram.to(device)
            original_logits = base_model(spectrogram).logits
            logits = original_logits[:, indices]
            
            if not no_masking:
                predicted_class = id_mapping[logits.argmax(dim=-1).item()]
                #print(labels)
                #correct_classes = [id_mapping[idx] for idx, i in enumerate(labels[0]) if i == 1]
                #correct_logits = original_logits[:, correct_classes]
                #predicted_class = id_mapping[correct_classes[correct_logits.argmax(dim=-1).item()]]
                #predicted_class = id_mapping[original_logits.argmax(dim=-1).item()]
                #predicted_class = id_mapping[correct_classes]
                #print(f"Predicted: {predicted_class}, Correct: {correct_classes}")
                channels, _, predicted_class = topk_active_channels(
                    model, classification_head, spectrogram, k=1, U=u_matrix, predicted_class=predicted_class
                )

                image_prototypes = get_image_prototypes(
                    model=model, image=spectrogram, channels=channels, device=device,
                    purity_config=purity_config, U=u_matrix, modified_head=classification_head, rescale=False
                )
                
                single_audio_path = audio_path[0]

                filtered_audio = get_filtered_audio(
                    single_audio_path, purity_type, image_prototypes[channels[0]][1],
                    (spectrogram.shape[-1], spectrogram.shape[-2]), random
                )

                new_spectrogram = dataloader.dataset.feature_extractor(
                    filtered_audio, padding="max_length", return_tensors="pt"
                ).to(device)
            
                logits = base_model(new_spectrogram).logits[:, indices]
                plt.close("all")
            
            labels_tensor = torch.tensor(labels, device=device, dtype=torch.int32)
            top1_metric.update(logits.cpu(), labels_tensor.cpu())
            cmap_metric.update(logits.cpu(), labels_tensor.cpu())
            auroc_metric.update(logits.cpu(), labels_tensor.cpu())
            eer_metric.update(logits.cpu(), labels_tensor.cpu())

    return top1_metric.compute(), cmap_metric.compute(), auroc_metric.compute(), eer_metric.compute()


def evaluate(args: argparse.Namespace) -> None:
    """Main evaluation orchestrator."""
    config = load_config(args.config_path)
    wandb_config = load_config(args.wandb_config_path)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    os.makedirs(args.output_path, exist_ok=True)

    if args.random:
        name = f"eval_{args.dataset_name}_{config['purity']['purity_type']}_random"
    else: 
        name = f"eval_{args.dataset_name}_{config['purity']['purity_type']}"
    # Initialize wandb
    #wandb.init(
    #    project=wandb_config["wandb"]["project"],
    #    entity=wandb_config["wandb"]["entity"],
    #    name=wandb_config["wandb"]["name"] or name,
    #    job_type=wandb_config["wandb"]["job_type"],
    #    group=wandb_config["wandb"]["group"],
    #    tags=wandb_config["wandb"]["tags"],
    #    config={**vars(args), **config},
    #)

    base_model, model, u_matrix, classification_head, num_channels = setup_model_and_components(args, config, device)
    metrics = {
        "top1": [],
        "cmAP": [],
        "AUROC": [],
        "EER": [],
    }
    # Prepare dataloaders
    for dataset_name in ["melgan", "melgan_large", "multi_band_melgan", "full_band_melgan", "hifiGAN", "parallel_wavegan", "waveglow"]:
        config["datasets"]["dataset_name"] = dataset_name
        config["datasets"]["name"] = dataset_name
        dl_params = {
            "root_dir": config["datasets"]["path"],
            "dataset": config["datasets"]["type"],
            "dataset_config": config["datasets"],
            "audio_config": config["audio_processing"],
            "scenarios": config["datasets"].get("scenarios"),
            "batch_size": BATCH_SIZE,
            "num_workers": NUM_WORKERS,
            "pin_memory": True,
            "reduced_number": config["datasets"].get("reduced_number"),
        }
        
        #config["datasets"]["dataset_name"] = args.dataset_name
        
        test_loader = get_dataloader(subset="test", **dl_params)

        top1, cmap, auroc, eer = run_evaluation(
            base_model, model, u_matrix, classification_head, test_loader, config, device, args.random, args.no_masking
        )
        print(dataset_name)
        metrics["top1"].append(top1)
        metrics["cmAP"].append(cmap)
        metrics["AUROC"].append(auroc)
        metrics["EER"].append(eer)
        print(f"Top-1 Accuracy: {top1:.4f}")
        print(f"cmAP: {cmap:.4f}")
        print(f"AUROC: {auroc:.4f}")
        print(f"EER: {eer:.4f}")
        gc.collect()

    # Log metrics to wandb
    #wandb.log({
    #    "test/top1_accuracy": np.mean(metrics["top1"]),
    #    "test/cmAP": np.mean(metrics["cmAP"]),
    #    "test/AUROC": np.mean(metrics["AUROC"]),
    #    "test/EER": np.mean(metrics["EER"]),
    #})
    print(f"Top-1 Accuracy: {np.mean(metrics['top1']):.4f}")
    print(f"cmAP: {np.mean(metrics['cmAP']):.4f}")
    print(f"AUROC: {np.mean(metrics['AUROC']):.4f}")
    print(f"EER: {np.mean(metrics['EER']):.4f}")
    #wandb.finish()


def main() -> None:
    """Main entry point for the evaluation script."""
    parser = argparse.ArgumentParser(description="Evaluate a model with prototypes.")
    parser.add_argument("--output_path", type=str, required=True, help="Path to save outputs.")
    parser.add_argument("--config_path", type=str, required=True, help="Path to the config YAML.")
    parser.add_argument("--wandb_config_path", type=str, default="configs/wandb_config.yaml", help="Path to wandb config YAML.")
    parser.add_argument("--model_name", type=str, default="spectrogram_resnet", choices=list(model_list.keys()))
    parser.add_argument("--model_path", type=str, help="Path to model weights.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--dataset_name", type=str, default="SNE", help="Birdset subset name.")
    parser.add_argument("--random", action="store_true", help="Use random masking.")
    parser.add_argument("--no_masking", action="store_true", help="Turn off masking.")
    

    args = parser.parse_args()
    #set_seed(args.seed)
    evaluate(args)


if __name__ == "__main__":
    main()
