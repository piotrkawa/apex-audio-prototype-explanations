import io
import os

import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
import torch
from transformers import AutoFeatureExtractor
from matplotlib.colors import LinearSegmentedColormap
from torch import Tensor, nn


def get_y_transform(spectrogram, sr: int = 32_000, hop_length: int = 256):
    if spectrogram.ndim == 4:
        spectrogram = spectrogram[0, 0, :, :]
    elif spectrogram.ndim == 3:
        spectrogram = spectrogram[0, :, :]
    if isinstance(spectrogram, torch.Tensor):
        spectrogram = spectrogram.numpy()
    plt.figure(figsize=(16, 8))
    librosa.display.specshow(
        spectrogram,
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        y_axis="mel",
    )
    plt.axis("off")
    plt.tight_layout()
    ax = plt.gca()
    freqs = librosa.mel_frequencies(n_mels=256, fmin=0, fmax=16000)

    def bin_to_visual_ratio(bin_index):
        """
        Returns the vertical position as a ratio (0.0 to 1.0)
        where 0 is the bottom of the y-axis and 1 is the top.
        """
        bin_index = 255 - bin_index  # Invert bin index to match visual orientation
        # print(bin_index)
        # print(freqs)
        hz_val = freqs[bin_index]
        pixels = ax.transData.transform((0, hz_val))
        axis_ratio = ax.transAxes.inverted().transform(pixels)[1]
        return 1 - axis_ratio

    return bin_to_visual_ratio


def render_spectrogram_to_image(
    spectrogram: torch.Tensor | np.ndarray,
    sr: int = 32_000,
    hop_length: int = 256,
    heatmap: np.ndarray = None,
) -> Image.Image:
    if spectrogram.ndim == 4:
        spectrogram = spectrogram[0, 0, :, :]
    elif spectrogram.ndim == 3:
        spectrogram = spectrogram[0, :, :]

    if isinstance(spectrogram, torch.Tensor):
        spectrogram = spectrogram.numpy()
    min_value_spectrogram = np.min(spectrogram)
    max_value_spectrogram = np.max(spectrogram)
    spectrogram_min_max_normalized = (spectrogram - min_value_spectrogram) / (
        max_value_spectrogram - min_value_spectrogram
    )
    colormap = plt.get_cmap("magma")
    spectrogram = colormap(spectrogram_min_max_normalized)
    if heatmap is not None:
        heatmap = heatmap - np.amin(heatmap)
        heatmap /= np.amax(heatmap)
        colormap_heatmap = plt.get_cmap("Reds")
        heatmap = colormap_heatmap(heatmap)

        spectrogram = 0.6 * spectrogram + 0.4 * heatmap

    buf = io.BytesIO()
    plt.figure(figsize=(16, 8))
    librosa.display.specshow(
        spectrogram,
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        y_axis="mel",
    )
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close()
    buf.seek(0)
    return Image.open(buf)


def render_heatmap_to_image(heatmap: np.ndarray) -> Image.Image:
    heatmap = heatmap - np.amin(heatmap)
    heatmap /= np.amax(heatmap)
    colormap_heatmap = plt.get_cmap("Reds")
    heatmap_colored = colormap_heatmap(heatmap)

    buf = io.BytesIO()
    plt.figure(figsize=(16, 8))
    librosa.display.specshow(
        heatmap_colored,
    )
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close()
    buf.seek(0)
    return Image.open(buf)


def draw_on_spectrogram(
    img: Image.Image,
    boxes: list,
    save_path: str = None,
    width: int = 10,
    color: tuple[int, int, int] = (0, 255, 0),
) -> Image.Image:
    draw = ImageDraw.Draw(img)
    for box in boxes:
        draw.rectangle(box, outline=color, width=width)  # box: (x0, y0, x1, y1)
    if save_path is not None:
        img.save(save_path)
    return img


def stack_images_vertically(img1, img2, output_path=None):
    width1, height1 = img1.size
    width2, height2 = img2.size

    new_width = max(width1, width2)
    new_height = height1 + height2

    new_image = Image.new("RGB", (new_width, new_height), color=(255, 255, 255))
    new_image.paste(img1, (0, 0))
    new_image.paste(img2, (0, height1))
    if output_path is not None:
        new_image.save(output_path)
    return new_image


def visualize_diff_spectrogram(
    dataset_path: str, name: str, filename: str, rescaled_coordinates=None
):
    ljspeech_dir = os.path.join(dataset_path, "LJSpeech-1.1", "wavs")
    wavefake_dir = os.path.join(dataset_path, "wavefake", f"ljspeech_{name}")
    filename = filename.replace("_generated", "")
    filename = filename.replace("_gen", "")
    real_path = os.path.join(ljspeech_dir, f"{filename}.wav")
    if os.path.exists(os.path.join(wavefake_dir, f"{filename}_gen.wav")):
        fake_path = os.path.join(wavefake_dir, f"{filename}_gen.wav")
    elif os.path.exists(os.path.join(wavefake_dir, f"{filename}_generated.wav")):
        fake_path = os.path.join(wavefake_dir, f"{filename}_generated.wav")
    else:
        fake_path = os.path.join(wavefake_dir, f"{filename}.wav")

    audio_real, sr_real = librosa.load(real_path, sr=32_000)
    audio_fake, sr_fake = librosa.load(fake_path, sr=32_000)

    feature_extractor = AutoFeatureExtractor.from_pretrained(
        f"DBD-research-group/AudioProtoPNet-5-BirdSet-XCL", trust_remote_code=True
    )

    spectrogram_real = feature_extractor(
        audio_real, padding="max_length", return_tensors="pt"
    )
    spectrogram_real = (spectrogram_real - spectrogram_real.min()) / (
        spectrogram_real.max() - spectrogram_real.min()
    )
    spectrogram_fake = feature_extractor(
        audio_fake, padding="max_length", return_tensors="pt"
    )
    spectrogram_fake = (spectrogram_fake - spectrogram_fake.min()) / (
        spectrogram_fake.max() - spectrogram_fake.min()
    )

    diff = spectrogram_fake[0, 0] - spectrogram_real[0, 0]
    diff = torch.abs(diff)

    diff_image = render_spectrogram_to_image(diff)
    if rescaled_coordinates is not None:
        diff_image = draw_on_spectrogram(diff_image, rescaled_coordinates)
    return diff_image


def get_heatmap(
    model: nn.Module,
    modified_head: nn.Module,
    images: Tensor,
    batch_size: int = 1,
    device: torch.device | str | None = None,
    threshold: float = 0.1,
) -> np.ndarray:
    """
    Generates heatmaps for given images based on the activations of the last
    convolutional layer of a neural network model.

    Args:
        model (nn.Module): The neural network model.
        images (Tensor): Input images.
        batch_size (int): Batch size for processing images.
        device (torch.device | str): Device to use for computation.
        threshold (float, optional): Threshold for heatmap visualization from range (0, 0.5). Defaults to 0.1.

    Returns:
        np.ndarray: Rescaled heatmap array interpolated to the input image size.
    """

    if device is None:
        device = next(model.parameters()).device

    def process_batch(batch):
        """
        Process a batch of images through the model.

        Args:
            batch (Tensor): Batch of images.

        Returns:
            tuple: Tuple containing:
                - Tensor: Logits.
                - Tensor: Last convolutional layer activations.
                - Tensor: Predicted labels.
        """
        image = batch.to(device, non_blocking=True)
        I = model(image)
        lts = modified_head(I)
        outs = modified_head._preprocess_input(I)
        y = torch.argmax(lts, dim=1)
        return lts, outs, y

    with torch.inference_mode():
        weight = modified_head.A.to(device)
        # Process images in batches
        results = map(process_batch, torch.split(images, batch_size, dim=0))
        logits, last_conv, y_pred = zip(*results)

        # Concatenate results
        logits = torch.cat(logits, dim=0)
        last_conv = torch.cat(last_conv, dim=0)
        y_pred = torch.cat(y_pred, dim=0)

        # Generate heatmap
        heatmap = torch.einsum("bi,biwh->biwh", weight[y_pred], last_conv)
        mask = (heatmap.abs() > 0).float()
        if modified_head.b is not None:
            heatmap = heatmap + modified_head.b[y_pred].view(-1, 1, 1, 1).div(
                last_conv.shape[1]
            )
        heatmap = heatmap * mask

        # Normalize the heatmap for visualization
        heatmap = heatmap / torch.flatten(heatmap, start_dim=1, end_dim=-1).abs().max(
            dim=-1
        ).values.view(
            -1, 1, 1, 1
        )  # changing value to [-1, 1]
        heatmap = torch.nn.functional.relu(heatmap)  # only positive values
        heatmap_rescaled = (
            torch.nn.functional.interpolate(
                heatmap,
                images.shape[-2:],
                mode="bilinear",
            )
            .detach()
            .cpu()
            .numpy()
        )

    return heatmap_rescaled
