import argparse
import os
import torch
from pathlib import Path
from typing import Any
import yaml

import numpy as np

from apex.math_utils import parametrize_invertible, parametrize_orthogonal
from apex.main_audio import get_dataloader
from apex.utils import set_seed
import matplotlib.pyplot as plt
from apex.models import load_model, model_list, get_modified_head
from apex.prototype_utils import (
    generate_prototypes, topk_active_channels, get_image_prototypes, visualize_explanations, get_visualized_prototypes, get_prototypes_purity,
    get_mean_purity_vectors, plot_normalized_vector, visualize_results, save_audio_fragment, save_audio
)
from apex.audio_vis import get_heatmap, stack_images_vertically, render_heatmap_to_image

matrix_type = {
    "orthogonal": parametrize_orthogonal,
    "invertible": parametrize_invertible,
}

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

def explain_prediction(args):
    config = load_config(args.config_path)
    purity_config = config["purity"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs(args.output_path, exist_ok=True)

    base_model, model, transform, num_channels = load_model(
        model_name=args.model_name,
        device=device,
        custom_weights_path=args.model_path,
        num_classes=config["datasets"]["num_classes"],
    )
    base_model = base_model.to(device).eval()
    model = model.to(device).eval()
    print(f"Model {args.model_name} initialized without classification head.")

    dataloader = get_dataloader(
        root_dir=config["datasets"]["path"],
        dataset=config["datasets"]["type"],
        dataset_config=config["datasets"],
        subset="train",
        audio_config=config["audio_processing"],
        scenarios=config["datasets"].get("scenarios"),
        batch_size=args.batch_size,
        num_workers=8,
        pin_memory=True,
        reduced_number=config["datasets"].get("reduced_number"),
    )

    if args.use_identity_matrix:
        U = torch.eye(num_channels, device=device)
        args.matrix_type = "identity"
    else:
        U_path = os.path.join(args.output_path, f"{args.matrix_type}.pt")
        if os.path.exists(U_path):
            U = matrix_type[args.matrix_type](torch.load(U_path).to(device))
        else:
            raise Exception(f"Matrix U not found at {U_path}. Run train_purity first or set --use-identity-matrix.")

    positive_prototypes = generate_prototypes(
        model=model,
        dataloader=dataloader,
        num_channels=num_channels,
        N=args.N+1,
        U=U,
        output_path=args.output_path
    )
    print("Prototypes created.")
    
    classification_head = get_modified_head(base_model, args.model_name, U)

    dataloader_test = get_dataloader(
        root_dir=config["datasets"]["path"],
        dataset=config["datasets"]["type"],
        dataset_config=config["datasets"],
        subset="test",
        audio_config=config["audio_processing"],
        scenarios=config["datasets"].get("scenarios"),
        batch_size=args.batch_size,
        num_workers=8,
        pin_memory=True,
        reduced_number=config["datasets"].get("reduced_number"),
    )
    
    for spectrogram, label, scenario, path, index in dataloader_test.dataset:
        if index >= args.repeat:
            break
        file_name = path.split("/")[-1].split(".")[0]
        channels, weights, predicted_class = topk_active_channels(model, classification_head, spectrogram.unsqueeze(0), k=args.k, U=U)
        predicted_class = dataloader_test.dataset.id2label[predicted_class]
        image_prototypes = get_image_prototypes(
            model=model,
            image=spectrogram.unsqueeze(0).cuda(),
            channels=channels,
            device=device,
            purity_config=purity_config,
            U=U,
            modified_head=classification_head,
            img_fn=args.img_fn,
        )
        
        if args.save_heatmap:
            heatmap = get_heatmap(
                model=model,
                modified_head=classification_head,
                images=spectrogram.unsqueeze(0),
                batch_size=1,
                device=device,
            )
            heatmap = heatmap.squeeze(0)
            img1 = render_heatmap_to_image(heatmap[channels[0]])
            img2 = image_prototypes[channels[0]][0]
            os.makedirs(os.path.join(args.output_path, "Heatmaps"), exist_ok=True) 
            stack_images_vertically(img1, img2, output_path=os.path.join(args.output_path, "Heatmaps", f"{index}.png"))
            
        results = get_visualized_prototypes(model=model,
                                            positive_prototypes=positive_prototypes,
                                            orig_dataloader=dataloader,
                                            channels=channels,
                                            device=device,
                                            U=U,
                                            modified_head=classification_head,
                                            img_fn=args.img_fn,
                                            purity_config=purity_config,
                                            )
        
        labels = [i for i, x in enumerate(label) if x == 1]
        if dataloader_test.dataset.id_mapping is not None:
            labels = [dataloader_test.dataset.id_mapping[x] for x in labels]
        labels = [dataloader_test.dataset.id2label[x] for x in labels]
        label = '_'.join(labels)
        if args.use_identity_matrix:
            dir_name = "Identity_Explanations"
        else:
            dir_name = "Explanations"
        if predicted_class in labels:
            explanations_path = os.path.join(args.output_path, dir_name, "Corrent")
        else:
            explanations_path = os.path.join(args.output_path, dir_name, "Incorrect")
        audio_explanation_path = os.path.join(args.output_path, "Audio_Explanations")
        os.makedirs(f"{audio_explanation_path}/{str(index)}", exist_ok=True)
        save_audio_fragment(audio_path=path, output_path=f"{audio_explanation_path}/{str(index)}/original.wav", fragment_start=0, fragment_end=1)
        for i, info in enumerate(results[channels[0]]['1_info']):
            #save_audio_fragment(audio_path=info['path'], output_path=f"{audio_explanation_path}/{str(index)}/prototype_{i}.wav", fragment_start=0, fragment_end=1)
            save_audio(info['audio'], output_path=f"{audio_explanation_path}/{str(index)}/prototype_{i}.wav")
            print("info", info['label'])
        visualize_explanations(results,
                            image_prototypes,
                            args.N,
                            explanations_path,
                            str(index),
                            class_name=label,
                            predicted_class=predicted_class,
                            file_name=file_name,
                            weights=weights,
                            dataset_path=config["datasets"]["path"],
                            dataset_name=config["datasets"].get("name", None))
        plt.close("all")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a model with prototypes.")
    parser.add_argument(
        "--output_path", type=str, required=True, help="Path to save outputs (plots, models, etc.)."
    )
    parser.add_argument(
        "--config_path", type=str, required=True, help="Path to the configuration YAML file."
    )
    parser.add_argument(
        "--model_name", type=str, default="spectrogram_resnet", 
        choices=list(model_list.keys()),
        help="Model architecture to use for training."
    )
    parser.add_argument(
        "--model_path", type=str, help="Path to model weights."
    )
    parser.add_argument(
        "--k", type=int, default=4, help="Number of channels to use."
    )
    parser.add_argument(
        "--N", type=int, default=4, help="Number of prototypes to use."
    )
    parser.add_argument(
        "--batch_size", type=int, default=512, help="Batch size for training."
    )
    parser.add_argument(
        "--matrix_type", type=str, default="invertible",
        choices=["orthogonal", "invertible"],
        help="Type of matrix to use to disentangle"
    )
    parser.add_argument(
        "--repeat", type=int, default=100, help="Number of images to explain."
    )
    parser.add_argument(
        "--image_path", type=str, default=None, help="Path to the image to explain."
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility."
    )
    parser.add_argument(
        "--img_fn", type=str, default="none", help="Type of image transform to apply for visualizing."
    )
    parser.add_argument(
        "--use_identity_matrix", action="store_true", help="Use the identity matrix as the U matrix."
    )
    parser.add_argument(
        "--save_heatmap", action="store_true", help="Use to save heatmap visualization."
    )

    args = parser.parse_args()
    set_seed(args.seed)

    explain_prediction(args)
