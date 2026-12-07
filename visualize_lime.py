from pathlib import Path
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from apex.utils import set_seed
from lime import lime_image
from skimage.segmentation import slic
from skimage.color import gray2rgb
from skimage.segmentation import mark_boundaries
import matplotlib.pyplot as plt
from PIL import Image

from main_audio import get_dataloader, load_config
from apex.models import load_model
from apex.audio_vis import (
    render_spectrogram_to_image,
    render_heatmap_to_image,
    stack_images_vertically,
)

SUPPORTED_MODELS = [
    "spectrogram_resnet",
    "convnext-base-224-22k",
]


class LimeModelWrapper(nn.Module):
    def __init__(self, model: nn.Module, model_name: str, device: torch.device):
        super().__init__()
        self.model = model
        self.model_name = model_name
        self.device = device

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.model_name == "spectrogram_resnet":
            # SpectrogramResNet expects (B, H, W), so squeeze the channel dim
            # Input: (B, 1, H, W) -> (B, H, W)
            x = x.squeeze(1)

        output = self.model(x)
        # Handle HuggingFace output objects
        if hasattr(output, "logits"):
            return output.logits
        return output


def build_lime_predict_fn(model_wrapper):
    def predict_fn(images: list[np.ndarray]) -> np.ndarray:
        model_wrapper.eval()

        batch = []
        for img in images:
            img_gray = img[..., 0]

            tensor = torch.from_numpy(img_gray).float()
            if tensor.ndim == 2:
                # Add channel dimension if missing
                tensor = tensor.unsqueeze(0).unsqueeze(0)
            elif tensor.ndim == 3:
                # Already has channel dimension
                tensor = tensor.unsqueeze(0)
            batch.append(tensor)

        batch_tensor = torch.cat(batch, dim=0).to(model_wrapper.device)

        with torch.no_grad():
            logits = model_wrapper(batch_tensor)
            probs = torch.sigmoid(logits)

        return probs.cpu().numpy()

    return predict_fn


def visualize_lime(
    spectrogram: np.ndarray,
    explanation,
    output_path: str,
    filename: str,
) -> None:
    top_label = explanation.top_labels[0]
    mask = explanation.get_image_and_mask(
        top_label,
        positive_only=True,
        num_features=10,
        hide_rest=False,
    )[1]
    mask = mask.squeeze()
    mask = mask.astype(np.float32)
    img1 = render_heatmap_to_image(mask)
    img2 = render_spectrogram_to_image(spectrogram=spectrogram, heatmap=mask)
    lime_dir = os.path.join(output_path, "LIME")
    os.makedirs(lime_dir, exist_ok=True)
    stack_images_vertically(
        img1, img2, output_path=os.path.join(lime_dir, f"{filename}.png")
    )


def run_lime(args: argparse.Namespace) -> None:
    config = load_config(args.config_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs(args.output_path, exist_ok=True)

    base_model, _, _, _ = load_model(
        model_name=args.model_name,
        device=device,
        custom_weights_path=args.model_path,
        num_classes=config["datasets"]["num_classes"],
        return_repr=False,
    )
    base_model = base_model.to(device).eval()

    wrapped_model = LimeModelWrapper(base_model, args.model_name, device)

    predict_fn = build_lime_predict_fn(wrapped_model)

    dataloader = get_dataloader(
        root_dir=config["datasets"]["path"],
        dataset=config["datasets"]["type"],
        subset="test",
        dataset_config=config["datasets"],
        audio_config=config["audio_processing"],
        scenarios=config["datasets"].get("scenarios"),
        batch_size=1,
        num_workers=4,
        pin_memory=True,
    )

    explainer = lime_image.LimeImageExplainer()

    for idx in range(args.repeat):
        spectrogram, label, scenario, path, _ = dataloader.dataset[idx]
        filename = Path(path).stem

        if isinstance(spectrogram, torch.Tensor):
            spec_np = spectrogram.numpy()
        else:
            spec_np = spectrogram

        spec_np = (spec_np - spec_np.min()) / (spec_np.max() - spec_np.min() + 1e-8)

        rgb_image = gray2rgb(spec_np)

        explanation = explainer.explain_instance(
            rgb_image,
            predict_fn,
            top_labels=1,
            hide_color=0,
            num_samples=args.num_lime_samples,
            segmentation_fn=lambda x: slic(x, n_segments=100),
        )

        visualize_lime(
            spectrogram=spec_np,
            explanation=explanation,
            output_path=args.output_path,
            filename=str(idx),
        )

    print(f"LIME visualizations saved to {args.output_path}/LIME/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate LIME visualizations for audio models."
    )

    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--config_path", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="spectrogram_resnet")
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--repeat", type=int, default=200)
    parser.add_argument("--num_lime_samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    set_seed(args.seed)

    run_lime(args)
