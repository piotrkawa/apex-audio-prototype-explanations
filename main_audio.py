import os
import argparse
from pathlib import Path
from typing import Any
import torch
import json
import yaml
import numpy as np
from torch.utils.data import DataLoader
import wandb

from apex.train import Trainer
from apex.utils import set_seed
from apex.math_utils import parametrize_invertible, parametrize_orthogonal
from apex.audio_data import (
    ASVSpoof2019LA,
    BirdsOriginalDataset,
    VADDetectionDataset,
    WaveFakeDataset,
    WaveFakeDatasetNew
)
from apex.models import load_model, model_list
from apex.prototype_utils import (
    generate_prototypes,
    get_visualized_prototypes,
    get_purity,
    get_prototypes_purity,
    visualize_results,
    visualize_combined_results,
    visualize_deviation
)
from apex.schedulers import schedulers

matrix_type = {
    "orthogonal": parametrize_orthogonal,
    "invertible": parametrize_invertible,
}

def get_dataloader(
    root_dir: str,
    dataset: str,
    subset: str,
    dataset_config: dict,
    audio_config: dict,
    scenarios: list[str],
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    reduced_number: int | None = None
    ):
    match dataset:
        case "asv19":
            dataset = ASVSpoof2019LA(
                path=root_dir,
                subset=subset,
                audio_config=audio_config,
            )
        case "wavefake":
            dataset = WaveFakeDataset(
                path=root_dir,
                subset=subset,
                audio_config=audio_config,
            )
        case "wavefake_new":
            dataset = WaveFakeDatasetNew(
                path=root_dir,
                subset=subset,
                name=dataset_config.get("name", "waveglow")
            )
        case "vad":
            dataset = VADDetectionDataset(
                root_dir=root_dir,
                scenarios=scenarios,
                subset=subset,
                audio_config=audio_config,
            )
        case "birds_manual":
            dataset = BirdsManualDataset(
                root_dir=root_dir,
                subset=subset,
                audio_config=audio_config,
            )
        case "birds_dataset":
            dataset = BirdsOriginalDataset(
                root_dir=root_dir,
                subset=subset,
                audio_config=audio_config,
                dataset_config=dataset_config,
            )
        case _:
            raise ValueError(f"Dataset {dataset} not supported")

    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
    )
    if reduced_number:
        if dataset == "birds_dataset":
            raise NotImplementedError("Reducing dataset is not supported for BirdsOriginalDataset")
        dataloader.dataset.samples = dataloader.dataset.samples.sample(reduced_number)
        print(f"Reduced dataset to {reduced_number} random samples")

    return dataloader



def load_config(config_path: str) -> dict[str, Any]:
    """Load configuration from YAML file.

    Args:
        config_path: Path to the configuration YAML file
        
    Returns:
        Dictionary containing configuration parameters
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        yaml.YAMLError: If config file is malformed
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    return config


def train_purity(args):
    config = load_config(args.config_path)
    if args.batch_size is None:
        args.batch_size = config.get("datasets", {}).get("batch_size", 32)
    purity_config = config["purity"]
    purity_fn = get_purity[purity_config["purity_fn"]]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs(args.output_path, exist_ok=True)

    base_model, model, transform, num_channels = load_model(args.model_name,
                                                            device=device,
                                                            custom_weights_path=args.weights_path,
                                                            num_classes=config['datasets'].get('num_classes'))
    model = model.to(device).eval()
    base_model = base_model.to(device).eval()
    print(f"Model {args.model_name} initialized without classification head.")

    dataloader = get_dataloader(
        root_dir=config["datasets"]["path"],
        dataset=config["datasets"]["type"],
        subset="train",
        dataset_config=config["datasets"],
        audio_config=config["audio_processing"],
        scenarios=config["datasets"].get("scenarios"),
        batch_size=args.batch_size,
        num_workers=8,
        pin_memory=True,
        reduced_number=config["datasets"].get("reduced_number"),
    )

    positive_prototypes = generate_prototypes(model, dataloader, num_channels, args.N)
    print("Prototypes created.")

    channels = torch.randint(low=0, high=num_channels, size=(10,)).tolist()
    result_before = get_visualized_prototypes(model, positive_prototypes, dataloader, channels, device, img_fn=args.img_fn, purity_config=purity_config)
    visualize_results(
        result=result_before,
        num_cols=args.N,
        output_path=args.output_path,
        name="Base_prototypes",
        purity_config=purity_config
    )
    visualize_deviation(result_before, args.N, args.output_path, "Base_histograms")

    purity = get_prototypes_purity(model, positive_prototypes, dataloader, range(num_channels), purity_fn=purity_fn, purity_config=purity_config)
    with open(os.path.join(args.output_path, "purity_base.json"), "w") as outfile: 
        json.dump(purity["avg_purity"], outfile, indent=4)

    q_scheduler = schedulers[args.scheduler_type](args.N_start, args.N_end, args.n_steps)
    q_list = q_scheduler.get_values_list(args.n_steps)
    trainer = Trainer(
        model=model,
        dataloader=dataloader,
        U_fn=matrix_type[args.matrix_type],
        dim=num_channels,
        device=device,
        num_channels=num_channels,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        purity_fn=purity_fn,
        purity_config=purity_config
    )
    U = trainer.get_train_fn()(q_list)
    trainer.save_matrix(args.output_path, f"{args.matrix_type}.pt")

    positive_prototypes = generate_prototypes(model, dataloader, num_channels, args.N, U, output_path=args.output_path)
    plot_path = os.path.join(args.output_path, f"{args.matrix_type}_train")
    trainer.plot_purity_over_epochs(plot_path)
    result_after = get_visualized_prototypes(model, positive_prototypes, dataloader, channels, device, U=U, img_fn=args.img_fn, purity_config=purity_config)
    visualize_combined_results(
        result_before=result_before, 
        result_after=result_after, 
        num_cols=args.N, 
        output_path=args.output_path,
        name="Trained_prototypes",
        purity_config=purity_config
    )
    visualize_deviation(result_after, args.N, args.output_path, "Trained_histograms")
    purity = get_prototypes_purity(model, positive_prototypes, dataloader, range(num_channels), purity_fn=purity_fn, U=U, purity_config=purity_config)
    with open(os.path.join(args.output_path, f"purity_after_{args.matrix_type}_train.json"), "w") as outfile: 
        json.dump(purity["avg_purity"], outfile, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a model with prototypes.")
    parser.add_argument(
        "--config_path", type=str, required=True, help="Path to the configuration YAML file."
    )
    parser.add_argument(
        "--weights_path", type=str, required=False, default=None, help="Path to the configuration YAML file."
    )
    parser.add_argument(
        "--output_path", type=str, required=True, help="Path to save outputs (plots, models, etc.)."
    )
    parser.add_argument(
        "--model_name", type=str, default="spectrogram_resnet",
        choices=list(model_list.keys()),
        help="Model architecture to use for training."
    )
    parser.add_argument(
        "--num_epochs", type=int, default=2, help="Number of training epochs at each step."
    )
    parser.add_argument(
        "--batch_size", type=int, default=None, help="Batch size for training. If None, uses config."
    )
    parser.add_argument(
        "--N", type=int, default=5, help="Number of prototypes per channel."
    )
    parser.add_argument(
        "--lr", type=float, default=0.001, help="Learning rate for training."
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility."
    )
    parser.add_argument(
        "--matrix_type", type=str, default="orthogonal",
        choices=["orthogonal", "invertible"],
        help="Type of matrix to use to disentangle"
    )
    parser.add_argument(
        "--N_start", type=int, default=100,
        help="Number of start prototype images to use during training"
    )
    parser.add_argument(
        "--N_end", type=int, default=5,
        help="Number of final prototype images to use during training"
    )
    parser.add_argument(
        "--n_steps", type=int, default=10,
        help="Number of steps for q scheduler"
    )
    parser.add_argument(
        "--scheduler_type", type=str, default="lin",
        choices=["lin", "exp", "log"],
        help="Type of scheduler for q"
    )
    parser.add_argument(
        "--img_fn", type=str, default="none", help="Type of image transform to apply for visualizing."
    )
    args = parser.parse_args()
    set_seed(args.seed)

    train_purity(args)
