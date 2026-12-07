import argparse
import os
from pathlib import Path

import numpy as np
import torch

from apex.utils import set_seed
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torch import nn
from PIL import Image

from main_audio import get_dataloader, load_config
from apex.models import load_model
from apex.audio_vis import (
    render_spectrogram_to_image,
    render_heatmap_to_image,
    stack_images_vertically,
)

# Supported models for GradCAM visualization
SUPPORTED_MODELS = [
    "spectrogram_resnet",
    "convnext-base-224-22k",
    "AudioProtoPNet-1-BirdSet-XCL",
    "AudioProtoPNet-5-BirdSet-XCL",
    "AudioProtoPNet-10-BirdSet-XCL",
    "AudioProtoPNet-20-BirdSet-XCL",
]


class GradCAMModelWrapper(nn.Module):
    """Wrapper to make models compatible with pytorch-grad-cam.

    grad-cam expects input in standard image format (B, C, H, W).
    Some models like SpectrogramResNet expect (B, H, W) and add the channel
    dimension internally. This wrapper handles the dimension conversion.

    Args:
        model: The original model.
        model_name: Name of the model architecture.
    """

    def __init__(self, model: nn.Module, model_name: str):
        super().__init__()
        self.model = model
        self.model_name = model_name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with dimension handling.

        Args:
            x: Input tensor of shape (B, C, H, W) where C=1 for spectrograms.

        Returns:
            Model output.
        """
        if self.model_name == "spectrogram_resnet":
            # SpectrogramResNet expects (B, H, W), so squeeze the channel dim
            # Input: (B, 1, H, W) -> (B, H, W)
            x = x.squeeze(1)
        output = self.model(x)
        # Handle HuggingFace output objects
        if hasattr(output, "logits"):
            return output.logits
        return output


def get_target_layer(model: nn.Module, model_name: str) -> list[nn.Module]:
    """Get the target layer for GradCAM based on model architecture.

    Args:
        model: The loaded model (base_model from load_model) or wrapped model.
        model_name: Name of the model architecture.

    Returns:
        List containing the target layer module(s) for GradCAM.

    Raises:
        ValueError: If model_name is not supported.
    """
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Model '{model_name}' is not supported for GradCAM. "
            f"Supported models: {SUPPORTED_MODELS}"
        )

    # If wrapped, get the inner model
    inner_model = model.model if isinstance(model, GradCAMModelWrapper) else model

    if model_name == "spectrogram_resnet":
        # SpectrogramResNet has resnet attribute with layer4 as last conv block
        return [inner_model.resnet.layer4[-1]]

    elif model_name == "convnext-base-224-22k":
        # ConvNeXt model from HuggingFace
        return [inner_model.convnext.encoder.stages[-1].layers[-1]]

    elif model_name.startswith("AudioProtoPNet"):
        raise NotImplementedError("GradCAM for AudioProtoPNet is not implemented yet.")

    raise ValueError(f"No target layer defined for model: {model_name}")


def visualize_gradcam(
    spectrogram: np.ndarray,
    cam_result: np.ndarray,
    output_path: str,
    filename: str,
) -> None:
    """Generate and save GradCAM visualizations.

    Creates both overlay and side-by-side visualizations.

    Args:
        spectrogram: Original spectrogram as numpy array.
        cam_result: GradCAM heatmap as numpy array.
        output_path: Base output directory.
        filename: Original audio filename (without extension).
    """
    img1 = render_heatmap_to_image(cam_result)
    img2 = render_spectrogram_to_image(spectrogram=spectrogram, heatmap=cam_result)
    gradcam_dir = os.path.join(output_path, "GradCAM")
    os.makedirs(gradcam_dir, exist_ok=True)
    stack_images_vertically(
        img1, img2, output_path=os.path.join(gradcam_dir, f"{filename}.png")
    )


def run_gradcam(args: argparse.Namespace) -> None:
    """Main function to run GradCAM visualization.

    Args:
        args: Command-line arguments.
    """
    # Validate model
    if args.model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Model '{args.model_name}' is not supported. "
            f"Supported models: {SUPPORTED_MODELS}"
        )

    # Load configuration
    config = load_config(args.config_path)

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create output directory
    os.makedirs(args.output_path, exist_ok=True)

    # Load model
    base_model, _, _, _ = load_model(
        model_name=args.model_name,
        device=device,
        custom_weights_path=args.model_path,
        num_classes=config["datasets"]["num_classes"],
        return_repr=False,
    )
    base_model = base_model.to(device).eval()
    print(f"Model {args.model_name} loaded successfully.")

    # Wrap model for grad-cam compatibility - there was a problem with dimensions
    wrapped_model = GradCAMModelWrapper(base_model, args.model_name)
    wrapped_model = wrapped_model.to(device).eval()

    # Get target layer for GradCAM (from wrapped model)
    target_layers = get_target_layer(wrapped_model, args.model_name)
    print(f"Target layer(s): {[type(layer).__name__ for layer in target_layers]}")

    # Load test dataloader
    dataloader = get_dataloader(
        root_dir=config["datasets"]["path"],
        dataset=config["datasets"]["type"],
        subset="test",
        dataset_config=config["datasets"],
        audio_config=config["audio_processing"],
        scenarios=config["datasets"].get("scenarios"),
        batch_size=1,  # Process one sample at a time for GradCAM
        num_workers=4,
        pin_memory=True,
        reduced_number=config["datasets"].get("reduced_number"),
    )
    print(f"Loaded {len(dataloader.dataset)} test samples.")

    # Process samples
    num_samples = min(args.num_samples, len(dataloader.dataset))

    print(f"Processing {num_samples} samples...")
    with GradCAM(model=wrapped_model, target_layers=target_layers) as gradcam:
        for idx in range(num_samples):
            # Get sample: (spectrogram, label, scenario/class_name, path, index)
            spectrogram, label, scenario, path, _ = dataloader.dataset[idx]

            # Extract filename from path
            filename = str(idx)

            # Prepare input tensor
            if isinstance(spectrogram, np.ndarray):
                input_tensor = torch.from_numpy(spectrogram).float()
            else:
                input_tensor = spectrogram.float()

            # Add batch and channel dimensions if needed to reach (B, C, H, W)
            # grad-cam expects standard image format (B, C, H, W)
            while input_tensor.ndim < 4:
                input_tensor = input_tensor.unsqueeze(0)

            # If we have more than 4 dimensions, we should probably squeeze
            while input_tensor.ndim > 4:
                input_tensor = input_tensor.squeeze(0)

            input_tensor = input_tensor.to(device)
            # Get prediction for display (use wrapped model for consistent input handling)
            with torch.no_grad():
                output = wrapped_model(input_tensor)
                predicted_class = output.argmax(dim=1).item()

            # Determine target class for GradCAM
            if args.target_class is not None:
                targets = [ClassifierOutputTarget(args.target_class)]
            else:
                targets = [ClassifierOutputTarget(predicted_class)]

            cam_result = gradcam(input_tensor=input_tensor, targets=targets)
            cam_result = cam_result[0]

            # Convert spectrogram to numpy for visualization
            if isinstance(spectrogram, torch.Tensor):
                spec_np = spectrogram.cpu().numpy()
            else:
                spec_np = spectrogram

            class_name = str(label)
            # Visualize and save
            visualize_gradcam(
                spectrogram=spec_np,
                cam_result=cam_result,
                output_path=args.output_path,
                filename=filename,
            )

    print(f"GradCAM visualizations saved to {args.output_path}/GradCAM/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate GradCAM visualizations for audio classification models."
    )
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="Path to save GradCAM visualizations.",
    )
    parser.add_argument(
        "--config_path",
        type=str,
        required=True,
        help="Path to the configuration YAML file.",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="spectrogram_resnet",
        choices=SUPPORTED_MODELS,
        help="Model architecture to use.",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Path to model weights.",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=100,
        help="Number of samples to visualize.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--target_class",
        type=int,
        default=None,
        help="Specific class index to visualize. If not set, uses predicted class.",
    )

    args = parser.parse_args()
    set_seed(args.seed)

    run_gradcam(args)
