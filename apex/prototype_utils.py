from copy import deepcopy
import shutil
import librosa
import torch
import matplotlib.pyplot as plt
import os
from typing import Callable
from pathlib import Path
import soundfile

import numpy as np
from torchvision.transforms import ToPILImage
from torchvision.transforms.functional import resize
import matplotlib.gridspec as gridspec
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import json

from PIL import Image
from apex.audio_vis import (
    render_spectrogram_to_image,
    draw_on_spectrogram,
    visualize_diff_spectrogram,
    get_heatmap,
    get_y_transform,
)
from apex.img_transforms import img_transforms


# TODO(PK): this should probably be modified
def compute_channel_activation(I):
    I_k = I.view(I.size(0), I.size(1), -1)  # (B, C, H, W) -> (B, C, H*W)
    return I_k.sum(dim=2)  # (B, C, H*W) -> (B, C)


def save_audio_fragment(
    audio_path: str, fragment_start: float, fragment_end: float, output_path: str | Path
):
    """
    Saves audio fragment to output_path.
    audio_path: path to audio file
    fragment_start: start time of fragment (relative, in percentage)
    fragment_end: end time of fragment (relative, in percentage)
    output_path: path to save audio fragment
    """
    duration = librosa.get_duration(path=audio_path)
    fragment_start = fragment_start * duration
    fragment_end = fragment_end * duration
    y, sr = librosa.load(
        audio_path,
        sr=None,
        offset=fragment_start,
        duration=fragment_end - fragment_start,
    )
    print(y)
    soundfile.write(output_path, y, sr)


def save_audio(audio, output_path: str):
    print(audio)
    soundfile.write(output_path, audio, 32000)


@torch.no_grad
def generate_prototypes(
    model: nn.Module,
    dataloader: DataLoader,
    num_channels: int = 512,
    N: int = 5,
    U: torch.Tensor | None = None,
    output_path: str | None = None,
):

    if output_path is not None:
        if os.path.exists(f"{output_path}/prototypes.json"):
            with open(f"{output_path}/prototypes.json", "r") as fp:
                prototypes = json.load(fp)
                prototypes = {int(k): v for k, v in prototypes.items()}
                return prototypes

    model.eval()
    device = next(model.parameters()).device
    images_list_pos = {k: [] for k in range(num_channels)}

    for batch_idx, (images, _, _, _, i) in tqdm(
        enumerate(dataloader), total=len(dataloader)
    ):
        images = images.to(device)
        I = model(images)
        if U is not None:
            I = pixelwise_multiply(I, U)

        batch_activations = compute_channel_activation(I)

        if batch_idx == 0:
            combined_activations_pos = batch_activations
        else:
            combined_activations_pos = torch.cat((batch_activations, activations_pos))

        activations_pos, top_pos_indices = torch.topk(
            combined_activations_pos,
            min(N, len(combined_activations_pos)),
            largest=True,
            dim=0,
            sorted=True,
        )

        for k in range(num_channels):
            indices = torch.tensor([k], device=images.device)
            top_pos_images = []

            for idx in torch.index_select(top_pos_indices, 1, indices).cpu():
                if idx < I.size(0):
                    top_pos_images.append(i[idx].item())
                else:
                    top_pos_images.append(images_list_pos[k][idx % I.size(0)])
            images_list_pos[k] = top_pos_images

    if output_path is not None:
        with open(f"{output_path}/prototypes.json", "w") as fp:
            json.dump(images_list_pos, fp)

    return images_list_pos


def calc_purity(
    I: torch.Tensor,
    c: int,
    purity_type: str,  # "time", "frequency", "square", "time_and_frequency"
) -> torch.Tensor:
    # I: [5, 512, 7, 7]
    # c: channel to inspect
    if I.ndim != 4:
        raise ValueError(
            f"Input tensor must have 4 dimensions (B, C, H, W), but got {I.ndim} dimensions."
        )

    batch_indices = torch.arange(I.size(0), device=I.device)
    I_k = I[
        batch_indices, c
    ]  # I = [5, 512, 7, 13] -> [5, 7, 13], [bs, feature_maps, h, w] -> [bs, h, w]

    match purity_type:
        case "time":
            # Average feature maps rows
            avg_I_k = torch.mean(I_k, dim=1)  # [5, 7, 13] -> [5, 13]
            # Find the column with the maximum average value and return this average
            max_col = torch.argmax(avg_I_k, dim=-1)
            # All feature maps averaged across rows
            avg_I = torch.mean(I, dim=2)
            # czy all_channel_values to [bs, 512] czy [bs, 512, 13]
            all_channel_values = avg_I[batch_indices, :, max_col]
        case "frequency":
            # Average feature maps columns
            avg_I_k = torch.mean(I_k, dim=2)  # [5, 7, 13] -> [5, 7]
            # Find the row with the maximum average value and return this average
            max_row = torch.argmax(avg_I_k, dim=-1)
            # All feature maps averaged across columns
            avg_I = torch.mean(I, dim=3)
            all_channel_values = avg_I[batch_indices, :, max_row]
        case "square":
            max_idx = torch.argmax(
                I_k.view(I_k.size(0), -1), dim=-1
            )  # maximum index in the flattened feature map
            w = I.size(-1)
            max_y, max_x = (
                max_idx // w,
                max_idx % w,
            )  # coordinates of the maximum value in the feature map
            all_channel_values = I[
                batch_indices, :, max_y, max_x
            ]  # bs, 512, w,h -> bs, 512

    l2_norm = torch.linalg.norm(all_channel_values, dim=-1).clamp_min(1e-8)
    if torch.is_tensor(c):
        purity = all_channel_values.gather(1, c.unsqueeze(1)).squeeze(1)
    else:
        purity = all_channel_values[:, c]
    normalized_purity = purity / l2_norm
    return normalized_purity  # [bs]


def get_purity_vector(I, c, purity_type: str):
    batch_indices = torch.arange(I.size(0), device=I.device)

    I_k = I[batch_indices, c]

    match purity_type:
        case "time":
            # Average feature maps rows
            avg_I_k = torch.mean(I_k, dim=1)  # [5, 7, 13] -> [5, 13]
            # Find the column with the maximum average value and return this average
            max_col = torch.argmax(avg_I_k, dim=-1)
            # All feature maps averaged across rows
            avg_I = torch.mean(I, dim=2)
            # czy all_channel_values to [bs, 512] czy [bs, 512, 13]
            all_channel_values = avg_I[batch_indices, :, max_col]
        case "frequency":
            # Average feature maps columns
            avg_I_k = torch.mean(I_k, dim=2)  # [5, 7, 13] -> [5, 7]
            # Find the row with the maximum average value and return this average
            max_row = torch.argmax(avg_I_k, dim=-1)
            # All feature maps averaged across columns
            avg_I = torch.mean(I, dim=3)
            all_channel_values = avg_I[batch_indices, :, max_row]
        case "square":
            max_idx = torch.argmax(
                I_k.view(I_k.size(0), -1), dim=-1
            )  # maximum index in the flattened feature map
            w = I.size(-1)
            max_y, max_x = (
                max_idx // w,
                max_idx % w,
            )  # coordinates of the maximum value in the feature map
            all_channel_values = I[
                batch_indices, :, max_y, max_x
            ]  # bs, 512, w,h -> bs, 512

    l2_norm = torch.linalg.norm(all_channel_values, dim=-1, keepdim=True).clamp_min(
        1e-8
    )
    return all_channel_values / l2_norm


def calc_purity_sum(I: torch.Tensor, c: int, purity_type: str):
    if I.ndim != 4:
        raise ValueError(
            f"Input tensor must have 4 dimensions (B, C, H, W), but got {I.ndim} dimensions."
        )

    batch_indices = torch.arange(I.size(0), device=I.device)

    I_k = I[batch_indices, c]

    s_k = torch.nn.functional.relu(I_k).unsqueeze(1)
    s = s_k * I
    s = torch.sum(s, dim=(-2, -1))
    normalized_s = s[batch_indices, c] / torch.linalg.vector_norm(s, dim=-1).clamp_min(
        1e-8
    )

    return normalized_s


def pixelwise_multiply(P, U):
    return torch.einsum("ij,bjhw->bihw", U, P)


@torch.no_grad
def get_prototypes_purity(
    model: nn.Module,
    positive_prototypes,
    orig_dataloader,
    channels,
    U=None,
    purity_fn: Callable = calc_purity,
    purity_config: dict = None,
):
    result = {}
    total_purity_normed = {1: 0, -1: 0}
    total_count = {1: 0, -1: 0}

    for c in tqdm(channels, total=len(channels), desc="Purity calculation"):
        result[c] = {}
        result[c][1] = []
        prototypes_idx = positive_prototypes[c]
        batch = torch.stack(
            [orig_dataloader.dataset[idx][0] for idx in prototypes_idx]
        ).to(next(model.parameters()).device)
        I = model(batch)
        if U is not None:
            I = pixelwise_multiply(I, U)

        match purity_config["purity_type"]:
            case "time":
                purity_normed = purity_fn(I, c, "time") * purity_config["lambda_time"]
            case "frequency":
                purity_normed = (
                    purity_fn(I, c, "frequency") * purity_config["lambda_frequency"]
                )
            case "time_and_frequency":
                purity_normed = (
                    purity_fn(I, c, "time") * purity_config["lambda_time"]
                    + purity_fn(I, c, "frequency") * purity_config["lambda_frequency"]
                )
            case "square":
                purity_normed = (
                    purity_fn(I, c, "square") * purity_config["lambda_square"]
                )

        for j in range(batch.size(0)):
            result[c][1].append(purity_normed[j].item())
            total_purity_normed[1] += purity_normed[j].item()
            total_count[1] += 1

    avg_positive_purity = (
        total_purity_normed[1] / total_count[1] if total_count[1] > 0 else 0
    )
    result["avg_purity"] = {
        "positive": avg_positive_purity,
    }
    return result


@torch.no_grad
def get_mean_purity_vectors(
    model,
    positive_prototypes,
    orig_dataloader,
    channels,
    purity_type: str,
    U=None,
):
    result = {}

    for c in tqdm(channels, total=len(channels), desc="Purity vector calculation"):
        prototypes_idx = positive_prototypes[c]
        batch = torch.stack(
            [orig_dataloader.dataset[idx][0] for idx in prototypes_idx]
        ).to(next(model.parameters()).device)
        I = model(batch)
        if U is not None:
            I = pixelwise_multiply(I, U)

        purity_vector = get_purity_vector(I, c, purity_type)
        result[c] = torch.mean(purity_vector, dim=0)

    return result


@torch.no_grad
def plot_normalized_vector(purity_vector_dict, output_path, top_n=16):
    os.makedirs(output_path, exist_ok=True)
    for key, vector in purity_vector_dict.items():
        normalized_vector = vector.detach().cpu().numpy()
        top_indices = np.argsort(normalized_vector)[-top_n:]
        top_values = normalized_vector[np.sort(top_indices)]

        plt.bar(range(top_values.shape[0]), top_values, width=1, edgecolor="black")
        plt.xticks(ticks=range(top_values.shape[0]), labels=range(top_n), fontsize=12)
        plt.ylim(0, 1)

        plot_file = os.path.join(output_path, f"normalized_vector_{key}.png")
        plt.savefig(plot_file, bbox_inches="tight", pad_inches=0)
        plt.close()


def get_max_frequency_roi(
    I_k: torch.Tensor, spectrogram_h: int, spectrogram_w: int, batch_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Average feature map across columns (time)
    avg_I_k_frequency = torch.mean(I_k, dim=2)  # [b,c,t] -> [b,c]
    max_row = torch.argmax(avg_I_k_frequency, dim=-1)
    fmap_h, fmap_w = I_k.size(-2), I_k.size(-1)  # height and width of the feature map
    scale_h, scale_w = (
        spectrogram_h / fmap_h,
        spectrogram_w / fmap_w,
    )  # scale factor: spectrogram -> feature map
    # TODO: check for exceeding shape
    y_end = (spectrogram_h - 1) - (max_row.float() * scale_h).long()
    y_start = (spectrogram_h - 1) - ((max_row + 1).float() * scale_h).long()
    x_start = torch.tensor([0] * batch_size).long()
    x_end = torch.tensor([spectrogram_w] * batch_size).long()
    return x_start, x_end, y_start, y_end


def get_max_time_roi(
    I_k: torch.Tensor, spectrogram_h: int, spectrogram_w: int, batch_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Average feature map across rows (channels)
    avg_I_k_time = torch.mean(
        I_k, dim=1
    )  # ([5, 4, 13]) [bs, dim, time] -> [5,13] [bs, time]
    # Find the column with the maximum average value
    max_col = torch.argmax(avg_I_k_time, dim=-1)
    fmap_h, fmap_w = I_k.size(-2), I_k.size(-1)  # height and width of the feature map
    scale_h, scale_w = (
        spectrogram_h / fmap_h,
        spectrogram_w / fmap_w,
    )  # scale factor for the height and width
    y_start = torch.tensor([0] * batch_size).long()
    y_end = torch.tensor([spectrogram_h] * batch_size).long()
    x_start = (max_col.float() * scale_w).long()
    x_end = ((max_col + 1).float() * scale_w).long()
    return x_start, x_end, y_start, y_end


def get_max_square_roi(
    I_k: torch.Tensor, spectrogram_h: int, spectrogram_w: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    max_idx = torch.argmax(
        I_k.view(I_k.size(0), -1), dim=-1
    )  # index of the max value in the feature map
    h, w = I_k.size(-2), I_k.size(-1)  # height and width of the feature map
    max_y, max_x = (
        max_idx // w,
        max_idx % w,
    )  # y and x coordinates of the max value (max value is computed from a flattened vector)
    scale_h, scale_w = (
        spectrogram_h / h,
        spectrogram_w / w,
    )  # scale factor for the height and width
    y_end = (spectrogram_h - 1) - (max_y.float() * scale_h).long()
    y_start = (spectrogram_h - 1) - ((max_y + 1).float() * scale_h).long()
    x_start = (max_x.float() * scale_w).long()
    x_end = ((max_x + 1).float() * scale_w).long()
    return x_start, x_end, y_start, y_end


@torch.no_grad
def get_visualized_prototypes(
    model: nn.Module,
    positive_prototypes: dict,
    orig_dataloader: DataLoader,
    channels: list,
    device: str,
    U: torch.Tensor | None = None,
    modified_head=None,
    transform: Callable | None = None,
    img_fn: str = "gray",
    purity_config: dict | None = None,
):
    if transform is None:
        transform = lambda batch: batch
    img_transform = img_transforms[img_fn]
    result = {}

    for c in channels:
        result[c] = {}
        result[c][1] = []
        result[c]["1_info"] = []
        prototypes_idx = positive_prototypes[c]
        batch = [orig_dataloader.dataset[idx] for idx in prototypes_idx]

        batch_images, batch_labels, batch_audio, batch_paths, _ = zip(*batch)
        batch = torch.stack(batch_images).to(device)
        spectrogram_h, spectrogram_w = batch.size(-2), batch.size(-1)

        I = model(batch)
        if U is not None:
            I = pixelwise_multiply(I, U)
        I_k = I[:, c]  # feature map for channel c

        roi_data = {}

        match purity_config["purity_type"]:
            case "time":
                x_start, x_end, y_start, y_end = get_max_time_roi(
                    I_k, spectrogram_h, spectrogram_w, batch.size(0)
                )
                roi_data["time"] = (x_start, x_end, y_start, y_end)
            case "frequency":
                x_start, x_end, y_start, y_end = get_max_frequency_roi(
                    I_k, spectrogram_h, spectrogram_w, batch.size(0)
                )
                roi_data["frequency"] = (x_start, x_end, y_start, y_end)
            case "time_and_frequency":
                x_start, x_end, y_start, y_end = get_max_time_roi(
                    I_k, spectrogram_h, spectrogram_w, batch.size(0)
                )
                roi_data["time"] = (x_start, x_end, y_start, y_end)
                x_start, x_end, y_start, y_end = get_max_frequency_roi(
                    I_k, spectrogram_h, spectrogram_w, batch.size(0)
                )
                roi_data["frequency"] = (x_start, x_end, y_start, y_end)
            case "square":
                x_start, x_end, y_start, y_end = get_max_square_roi(
                    I_k, spectrogram_h, spectrogram_w
                )
                roi_data["square"] = (x_start, x_end, y_start, y_end)
            case _:
                raise ValueError(
                    f"Invalid highlight type: {purity_config['purity_type']}"
                )

        R_k = resize(I_k.unsqueeze(1), (spectrogram_h, spectrogram_w))
        S_k = torch.nn.functional.relu(R_k)
        P_k = S_k / torch.max(S_k).clamp_min(1e-8)
        # Z = transform(batch)
        Z = batch
        # prototype_image = img_transform(P_k[i], Z[i])
        transform = get_y_transform(Z[0].cpu())

        for i in range(batch.size(0)):
            prototype_image = img_transform(P_k[i], Z[i])
            if modified_head is not None:
                heatmap = get_heatmap(
                    model=model,
                    modified_head=modified_head,
                    images=prototype_image,
                    batch_size=1,
                    device=device,
                )
                heatmap = heatmap.squeeze(0)
                spectrogram_img = render_spectrogram_to_image(
                    prototype_image.cpu(), heatmap=heatmap[c]
                )
            else:
                spectrogram_img = render_spectrogram_to_image(prototype_image.cpu())
            # Because rendering changes the image dimensions, we need to rescale original parameters
            rendered_spectrogram_width, rendered_spectrogram_height = (
                spectrogram_img.width,
                spectrogram_img.height,
            )
            height_scaling = rendered_spectrogram_height / spectrogram_h
            width_scaling = rendered_spectrogram_width / spectrogram_w

            information_dict = {}
            information_dict["path"] = batch_paths[i]
            if isinstance(batch_audio[i], torch.Tensor):
                information_dict["audio"] = batch_audio[i].cpu().numpy()[0]
            else:
                information_dict["audio"] = batch_audio[i]
            label = [k for k, x in enumerate(batch_labels[i]) if x == 1]
            print(label)
            if orig_dataloader.dataset.id_mapping is not None:
                label = [orig_dataloader.dataset.id_mapping[x] for x in label]
            print(label)
            label = [orig_dataloader.dataset.id2label[x] for x in label]
            print(label)
            label = "_".join(label)
            information_dict["label"] = label
            information_dict["coordinates"] = []

            if "time" in roi_data:
                x_start, x_end, y_start, y_end = roi_data["time"]
                original_coordinates = (
                    x_start[i].item(),
                    y_start[i].item(),
                    x_end[i].item() - 1,
                    y_end[i].item(),
                )  # (PK): why -1?
                fragment_start = original_coordinates[0] / spectrogram_w
                fragment_end = original_coordinates[2] / spectrogram_w

                rescaled_coordinates_xyxy = [
                    (
                        int(original_coordinates[0] * width_scaling),
                        0,
                        int(original_coordinates[2] * width_scaling),
                        rendered_spectrogram_height,
                    )
                ]
                spectrogram_img = draw_on_spectrogram(
                    spectrogram_img, rescaled_coordinates_xyxy
                )

                information_dict["time"] = (fragment_start, fragment_end)
                information_dict["coordinates"].extend(rescaled_coordinates_xyxy)

            if "frequency" in roi_data:
                x_start, x_end, y_start, y_end = roi_data["frequency"]
                original_coordinates = (
                    x_start[i].item(),
                    y_start[i].item() + 1,
                    x_end[i].item() - 1,
                    y_end[i].item(),
                )
                fragment_start = original_coordinates[1] / prototype_image.shape[0]
                fragment_end = original_coordinates[3] / prototype_image.shape[0]

                rescaled_coordinates_xyxy = [
                    (
                        0,
                        int(
                            transform(original_coordinates[1])
                            * rendered_spectrogram_height
                        )
                        + 1,
                        rendered_spectrogram_width,
                        int(
                            transform(original_coordinates[3])
                            * rendered_spectrogram_height
                        )
                        + 1,
                    )
                ]

                spectrogram_img = draw_on_spectrogram(
                    spectrogram_img, rescaled_coordinates_xyxy
                )

                information_dict["frequency"] = (fragment_start, fragment_end)
                information_dict["coordinates"].extend(rescaled_coordinates_xyxy)

            if "square" in roi_data:
                x_start, x_end, y_start, y_end = roi_data["square"]
                original_coordinates = (
                    x_start[i].item(),
                    y_start[i].item() + 1,
                    x_end[i].item() - 1,
                    y_end[i].item(),
                )
                fragment_start = original_coordinates[0] / prototype_image.shape[1]
                fragment_end = original_coordinates[2] / prototype_image.shape[1]

                rescaled_coordinates_xyxy = [
                    (
                        int(original_coordinates[0] * width_scaling),
                        int(
                            transform(original_coordinates[1])
                            * rendered_spectrogram_height
                        )
                        + 1,
                        int(original_coordinates[2] * width_scaling),
                        int(
                            transform(original_coordinates[3])
                            * rendered_spectrogram_height
                        )
                        + 1,
                    )
                ]
                spectrogram_img = draw_on_spectrogram(
                    spectrogram_img, rescaled_coordinates_xyxy
                )

                information_dict["square"] = (fragment_start, fragment_end)
                information_dict["coordinates"].extend(rescaled_coordinates_xyxy)

            result[c]["1_info"].append(information_dict)
            result[c][1].append(spectrogram_img)

    return result


@torch.no_grad
def get_image_prototypes(
    model,
    image,
    channels,
    device,
    purity_config: dict,
    U=None,
    modified_head=None,
    transform=None,
    img_fn="gray",
    rescale=True,
):
    if transform is None:
        transform = lambda batch: batch

    # if transform is None:
    #     mean = torch.tensor([0.485, 0.456, 0.406]).view(1, -1, 1, 1).to(device)
    #     std = torch.tensor([0.229, 0.224, 0.225]).view(1, -1, 1, 1).to(device)
    #     transform = lambda batch: batch * std + mean

    img_transform = img_transforms[img_fn]

    if image.ndim == 2:
        image = image.unsqueeze(0)
    # elif image.ndim != 4 or image.size(0) != 1:
    #     raise ValueError(f"Input tensor must have 3 or 4 dimensions (C, H, W) or (1, C, H, W), but got {image.ndim} dimensions.")
    image = image.to(device)

    result = {}
    batch = image
    Z = transform(batch)  # Apply normalization / un-normalization
    i = 0
    if modified_head is not None:
        heatmap = get_heatmap(
            model=model,
            modified_head=modified_head,
            images=image,
            batch_size=1,
            device=device,
        )
        heatmap = heatmap.squeeze(0)

    clean_img = ToPILImage()(Z[i].cpu())
    result["original_image"] = clean_img
    for c in channels:
        batch = image
        spectrogram_h, spectrogram_w = batch.size(-2), batch.size(-1)
        I = model(batch)
        if U is not None:
            I = pixelwise_multiply(I, U)
        I_k = I[:, c]

        ###### ROI HIGHLIGHTING ######
        roi_data = {}
        match purity_config["purity_type"]:
            case "time":
                x_start, x_end, y_start, y_end = get_max_time_roi(
                    I_k, spectrogram_h, spectrogram_w, batch.size(0)
                )
                roi_data["time"] = (x_start, x_end, y_start, y_end)
            case "frequency":
                x_start, x_end, y_start, y_end = get_max_frequency_roi(
                    I_k, spectrogram_h, spectrogram_w, batch.size(0)
                )
                roi_data["frequency"] = (x_start, x_end, y_start, y_end)
            case "time_and_frequency":
                x_start, x_end, y_start, y_end = get_max_time_roi(
                    I_k, spectrogram_h, spectrogram_w, batch.size(0)
                )
                roi_data["time"] = (x_start, x_end, y_start, y_end)
                x_start, x_end, y_start, y_end = get_max_frequency_roi(
                    I_k, spectrogram_h, spectrogram_w, batch.size(0)
                )
                roi_data["frequency"] = (x_start, x_end, y_start, y_end)
            case "square":
                x_start, x_end, y_start, y_end = get_max_square_roi(
                    I_k, spectrogram_h, spectrogram_w
                )
                roi_data["square"] = (x_start, x_end, y_start, y_end)
            case _:
                raise ValueError(
                    f"Invalid highlight type: {purity_config['purity_type']}"
                )

        R_k = resize(I_k.unsqueeze(1), (batch.size(-2), batch.size(-1)))
        S_k = torch.nn.functional.relu(R_k)
        P_k = S_k / torch.max(S_k).clamp_min(1e-8)
        Z = batch
        i = 0
        prototype_image = img_transform(P_k[i], Z[i])
        if modified_head is not None:
            spectrogram_img = render_spectrogram_to_image(
                Z[i].cpu(), heatmap=heatmap[c]
            )
        else:
            spectrogram_img = render_spectrogram_to_image(Z[i].cpu())
        transform = get_y_transform(Z[i].cpu())
        rendered_spectrogram_width, rendered_spectrogram_height = (
            spectrogram_img.width,
            spectrogram_img.height,
        )
        height_scaling = rendered_spectrogram_height / spectrogram_h
        width_scaling = rendered_spectrogram_width / spectrogram_w

        coordinates = []
        if "time" in roi_data:
            x_start, x_end, y_start, y_end = roi_data["time"]
            original_coordinates = (
                x_start[i].item(),
                y_start[i].item(),
                x_end[i].item() - 1,
                y_end[i].item(),
            )  # (PK): why -1?

            rescaled_coordinates_xyxy = [
                (
                    int(original_coordinates[0] * width_scaling),
                    0,
                    int(original_coordinates[2] * width_scaling),
                    rendered_spectrogram_height,
                )
            ]
            spectrogram_img = draw_on_spectrogram(
                spectrogram_img, rescaled_coordinates_xyxy
            )
            if rescale:
                coordinates.extend(rescaled_coordinates_xyxy)
            else:
                coordinates.append(original_coordinates)

        if "frequency" in roi_data:
            x_start, x_end, y_start, y_end = roi_data["frequency"]
            original_coordinates = (
                x_start[i].item(),
                y_start[i].item() + 1,
                x_end[i].item(),
                y_end[i].item(),
            )
            rescaled_coordinates_xyxy = [
                (
                    0,
                    int(
                        transform(original_coordinates[1]) * rendered_spectrogram_height
                    )
                    + 1,
                    rendered_spectrogram_width,
                    int(
                        transform(original_coordinates[3]) * rendered_spectrogram_height
                    )
                    + 1,
                )
            ]

            spectrogram_img = draw_on_spectrogram(
                spectrogram_img, rescaled_coordinates_xyxy
            )
            if rescale:
                coordinates.extend(rescaled_coordinates_xyxy)
            else:
                coordinates.append(original_coordinates)

        if "square" in roi_data:
            x_start, x_end, y_start, y_end = roi_data["square"]
            original_coordinates = (
                x_start[i].item(),
                y_start[i].item() + 1,
                x_end[i].item() - 1,
                y_end[i].item(),
            )
            rescaled_coordinates_xyxy = [
                (
                    int(original_coordinates[0] * width_scaling),
                    int(
                        transform(original_coordinates[1]) * rendered_spectrogram_height
                    )
                    + 1,
                    int(original_coordinates[2] * width_scaling),
                    int(
                        transform(original_coordinates[3]) * rendered_spectrogram_height
                    )
                    + 1,
                )
            ]
            spectrogram_img = draw_on_spectrogram(
                spectrogram_img, rescaled_coordinates_xyxy
            )
            if rescale:
                coordinates.extend(rescaled_coordinates_xyxy)
            else:
                coordinates.append(original_coordinates)

        ###### ROI HIGHLIGHTING ######

        result[c] = spectrogram_img, coordinates

    return result


def visualize_deviation(
    result, num_cols=5, output_path="./output", name="deviation_histograms", num_bins=20
):
    output_path = os.path.join(output_path, name)
    os.makedirs(output_path, exist_ok=True)

    for c, s_dict in result.items():
        fig, axes = plt.subplots(2, num_cols, figsize=(num_cols * 3, 6))
        row_idx = 0
        for s, images in s_dict.items():
            if s in ["-1_info", "1_info"]:
                continue

            for col_idx in range(num_cols):
                ax = axes[row_idx][col_idx] if num_cols > 1 else axes[row_idx]
                ax.clear()

                if col_idx < len(images):
                    img_pil = images[col_idx]
                    img_np = np.array(img_pil) / 255.0

                    deviation = (
                        np.abs(img_np[..., 0] - 0.5)
                        + np.abs(img_np[..., 1] - 0.5)
                        + np.abs(img_np[..., 2] - 0.5)
                    )

                    ax.hist(deviation.flatten(), bins=num_bins, color="blue", alpha=0.7)
                    ax.set_xlabel("L1 Distance from Gray")
                    ax.set_ylabel("Pixel Count")
                else:
                    ax.axis("off")

            if num_cols > 1:
                axes[row_idx][0].annotate(
                    "Positive prototypes" if s == -1 else "Positive prototypes",
                    xy=(0, 1),
                    xytext=(0, 10),
                    textcoords="offset points",
                    ha="center",
                    fontsize=12,
                    color="black",
                    xycoords="axes fraction",
                )
            else:
                axes[row_idx].annotate(
                    "Negative prototypes" if s == -1 else "Positive prototypes",
                    xy=(0, 1),
                    xytext=(0, 10),
                    textcoords="offset points",
                    ha="center",
                    fontsize=12,
                    color="black",
                    xycoords="axes fraction",
                )
            row_idx += 1

        plt.suptitle(f"Channel {c} - Deviation Histograms", fontsize=16, y=1.02)
        plt.tight_layout()

        output_file = os.path.join(output_path, f"channel_{c}_deviation.png")
        plt.savefig(output_file, bbox_inches="tight")
        plt.close(fig)

        print(f"Saved histogram visualization for Channel {c} to {output_file}")


def visualize_explanations(
    result,
    image_prototypes,
    num_cols=5,
    output_path="./output",
    name="selected_prototypes",
    class_name="Class",
    predicted_class="Class",
    file_name=None,
    dataset_path=None,
    dataset_name=None,
    weights=None,
):
    output_path = os.path.join(output_path, name)
    os.makedirs(output_path, exist_ok=True)

    channels = list(image_prototypes.keys())
    channels = channels[1:]
    num_rows = len(channels)
    if dataset_name is not None:
        num_rows *= 2
    fontsize = 24

    fig = plt.figure(figsize=((num_cols + 2) * 3, num_rows * 1.8))
    outer_gs = gridspec.GridSpec(
        num_rows,
        4,
        width_ratios=[1, 1, num_cols, 0.3],
        height_ratios=[0.55] * num_rows,
        hspace=0.01,
    )

    for idx, c in enumerate(channels):
        if dataset_name is not None:
            row_idx = idx * 2
        else:
            row_idx = idx

        if c not in result:
            continue
        image, coordinates = image_prototypes[c]
        ax_highlight = fig.add_subplot(outer_gs[row_idx, 1])
        ax_highlight.imshow(image)
        ax_highlight.axis("off")

        inner_gs = gridspec.GridSpecFromSubplotSpec(
            1,
            num_cols,
            subplot_spec=outer_gs[row_idx, 2],
            wspace=0.01,
        )

        if dataset_name is not None:
            inner_gs_diff = gridspec.GridSpecFromSubplotSpec(
                1,
                num_cols,
                subplot_spec=outer_gs[row_idx + 1, 2],
                wspace=0.01,
            )
            diff_plot = visualize_diff_spectrogram(
                dataset_path, dataset_name, file_name, coordinates
            )
            ax_highlight = fig.add_subplot(outer_gs[row_idx + 1, 1])
            ax_highlight.imshow(diff_plot)
            ax_highlight.axis("off")

        for col_idx, img_pil in enumerate(result[c][1][:num_cols]):
            ax_proto = fig.add_subplot(inner_gs[0, col_idx])
            name = result[c]["1_info"][col_idx]["path"].split("/")[-1].split(".")[0]
            label = result[c]["1_info"][col_idx]["label"]
            print("vis", label)
            ax_proto.set_title(f"{label}", fontsize=20)
            ax_proto.imshow(img_pil)
            ax_proto.axis("off")

            if dataset_name is not None:
                coordinates = result[c]["1_info"][col_idx]["coordinates"]
                diff_plot = visualize_diff_spectrogram(
                    dataset_path, dataset_name, name, coordinates
                )
                ax_diff = fig.add_subplot(inner_gs_diff[0, col_idx])
                ax_diff.imshow(diff_plot)
                ax_diff.axis("off")

    plt.subplots_adjust(top=0.9, bottom=0, left=0, right=1, hspace=0.01, wspace=0.15)

    output_file = os.path.join(
        output_path, f"explanations_{class_name}-{predicted_class}.png"
    )
    plt.savefig(output_file, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved explanations visualization to: {output_file}")


def visualize_results(
    result,
    num_cols: int = 5,
    output_path: str = "./output",
    name: str = "selected_prototypes",
    purity_config: dict | None = None,
):
    output_path = os.path.join(output_path, name)
    os.makedirs(output_path, exist_ok=True)

    for c, s_dict in result.items():
        positive_info = s_dict["1_info"]

        for s, images in s_dict.items():
            if s == "1_info":
                continue

            prototypes_type = "Positive"
            prototypes_info = positive_info

            # website stuff
            channel_dir = Path(output_path) / prototypes_type / f"channel_{c}"
            channel_dir.mkdir(parents=True, exist_ok=True)

            fig, axes = plt.subplots(
                1,
                num_cols + 1,
                figsize=(num_cols * 6 + 0.6, 6),
                gridspec_kw={"width_ratios": [1] * num_cols + [0.3]},
                dpi=600,
            )
            (Path(output_path) / prototypes_type).mkdir(parents=True, exist_ok=True)
            for col_idx in range(num_cols):
                ax = axes[col_idx] if num_cols > 1 else axes
                audio_path = prototypes_info[col_idx]["path"]
                ax.set_title(Path(audio_path).stem, fontsize=12)
                if col_idx < len(images):
                    img_pil = images[col_idx]
                    ax.imshow(img_pil)
                    ax.axis("off")
                else:
                    ax.axis("off")

                # Save audio fragment
                if purity_config["purity_type"] in ["time", "time_and_frequency"]:
                    audio_path = prototypes_info[col_idx]["path"]
                    fragment_start, fragment_end = prototypes_info[col_idx]["time"]
                    fragment_output_path = (
                        Path(output_path)
                        / prototypes_type
                        / str(Path(audio_path).stem + ".wav")
                    )
                    save_audio_fragment(
                        audio_path, fragment_start, fragment_end, fragment_output_path
                    )

                    # Website stuff
                    save_audio_fragment(
                        audio_path,
                        fragment_start,
                        fragment_end,
                        channel_dir / (Path(audio_path).stem + ".wav"),
                    )
                    img_pil.save(channel_dir / (Path(audio_path).stem + ".png"))

            ax_label = axes[-1]
            ax_label.axis("off")
            ax_label.text(
                0.2, 0.5, str(c), ha="center", va="center", rotation=90, fontsize=32
            )

            plt.subplots_adjust(wspace=0.01)  # Reduce horizontal space between subplots

            output_file = os.path.join(output_path, prototypes_type, f"channel_{c}.png")
            plt.savefig(output_file, bbox_inches="tight")
            plt.close(fig)

            print(
                f"Saved visualization for Channel {c} {prototypes_type} to {output_file}"
            )


def visualize_combined_results(
    result_before: dict,
    result_after: dict,
    num_cols: int = 5,
    output_path: str = "./output",
    name: str = "selected_prototypes",
    purity_config: dict | None = None,
):
    result_before = deepcopy(result_before)
    result_after = deepcopy(result_after)

    output_path = os.path.join(output_path, name)
    os.makedirs(output_path, exist_ok=True)

    for (c, s_dict_before), (_, s_dict_after) in zip(
        result_before.items(), result_after.items()
    ):
        before_positive_info = s_dict_before.pop("1_info")
        after_positive_info = s_dict_after.pop("1_info")

        for s, prototypes_type in [(1, "Positive")]:
            (Path(output_path) / prototypes_type).mkdir(parents=True, exist_ok=True)

            # website stuff
            channel_dir = Path(output_path) / prototypes_type / f"channel_{c}"
            channel_dir.mkdir(parents=True, exist_ok=True)

            fig, axes = plt.subplots(2, num_cols, figsize=(num_cols * 3, 6))
            before_info = before_positive_info
            after_info = after_positive_info

            # Before visualization
            images_before = s_dict_before[1]
            for col_idx in range(num_cols):
                ax = axes[0][col_idx] if num_cols > 1 else axes[0]
                audio_path = before_info[col_idx]["path"]
                ax.set_title(Path(audio_path).stem)
                if col_idx < len(images_before):
                    img_pil = images_before[col_idx]
                    ax.imshow(img_pil)
                    ax.axis("off")
                else:
                    ax.axis("off")

                # Save BEFORE audio fragment
                if (
                    purity_config["purity_type"] == "time"
                    or purity_config["purity_type"] == "time_and_frequency"
                ):
                    audio_path = before_info[col_idx]["path"]
                    fragment_start, fragment_end = before_info[col_idx]["time"]
                    fragment_output_path = (
                        Path(output_path)
                        / prototypes_type
                        / str(Path(audio_path).stem + "__before.wav")
                    )
                    save_audio_fragment(
                        audio_path, fragment_start, fragment_end, fragment_output_path
                    )

                    # Website stuff
                    save_audio_fragment(
                        audio_path,
                        fragment_start,
                        fragment_end,
                        channel_dir / (f"before_{Path(audio_path).stem}" + ".wav"),
                    )

            axes[0][0].annotate(
                f"{prototypes_type} before",
                xy=(0, 1),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                fontsize=12,
                color="black",
                xycoords="axes fraction",
            )

            # After visualization
            images_after = s_dict_after[1]
            for col_idx in range(num_cols):
                ax = axes[1][col_idx] if num_cols > 1 else axes[1]
                audio_path = after_info[col_idx]["path"]
                # audio_path, _, _, _, _ = next(iter(after_info[col_idx].values()))
                ax.set_title(Path(audio_path).stem)
                if col_idx < len(images_after):
                    img_pil = images_after[col_idx]
                    ax.imshow(img_pil)
                    ax.axis("off")
                else:
                    ax.axis("off")

                # Save AFTER audio fragment
                if (
                    purity_config["purity_type"] == "time"
                    or purity_config["purity_type"] == "time_and_frequency"
                ):
                    audio_path = after_info[col_idx]["path"]
                    fragment_start, fragment_end = after_info[col_idx]["time"]
                    fragment_output_path = (
                        Path(output_path)
                        / prototypes_type
                        / str(Path(audio_path).stem + "__after.wav")
                    )
                    save_audio_fragment(
                        audio_path, fragment_start, fragment_end, fragment_output_path
                    )

                    # Website stuff
                    save_audio_fragment(
                        audio_path,
                        fragment_start,
                        fragment_end,
                        channel_dir / (f"after_{Path(audio_path).stem}" + ".wav"),
                    )

            axes[1][0].annotate(
                f"{prototypes_type} after",
                xy=(0, 1),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                fontsize=12,
                color="black",
                xycoords="axes fraction",
            )

            plt.suptitle(f"Channel {c}", fontsize=16, y=1.02)
            plt.tight_layout()

            output_file = os.path.join(
                output_path, f"channel_{c}_{prototypes_type.lower()}.png"
            )
            plt.savefig(output_file, bbox_inches="tight")
            plt.close(fig)
            shutil.copy(output_file, channel_dir / "before_and_after.png")

            print(
                f"Saved {prototypes_type} visualization for Channel {c} to {output_file}"
            )


def calc_fk(I, c):
    if I.ndim != 4:
        raise ValueError(
            f"Input tensor must have 4 dimensions (B, C, H, W), but got {I.ndim} dimensions."
        )

    batch_indices = torch.arange(I.size(0), device=I.device)

    I_k = I[batch_indices, c]

    max_idx = torch.argmax(I_k.view(I_k.size(0), -1), dim=-1)

    w = I.size(-1)
    max_y, max_x = max_idx // w, max_idx % w

    all_channel_values = I[batch_indices, :, max_y, max_x]

    g_k = torch.mean(all_channel_values, dim=0)
    f_k = g_k / torch.linalg.norm(g_k, dim=-1, keepdim=True).clamp_min(1e-8)

    return f_k


def calc_coeffs(model, positive_prototypes, orig_dataloader):
    result = {}
    channels = positive_prototypes.keys()
    result[1] = []
    for c in channels:
        prototypes_idx = positive_prototypes[c]
        batch = torch.stack(
            [orig_dataloader.dataset[idx][0] for idx in prototypes_idx]
        ).to(next(model.parameters()).device)
        I = model(batch)
        result[1].append(calc_fk(I, c))
    result[1] = torch.stack(result[1])

    return result


@torch.no_grad
def topk_active_channels(
    model, classification_head, image, k=5, U=None, predicted_class=None
):
    if image.ndim == 2:
        image = image.unsqueeze(0)

    model.eval()
    linear_head = classification_head.A
    image = image.to(next(model.parameters()).device)
    I = model(image)
    if predicted_class is None:
        logits = classification_head(I)
        predicted_class = logits.argmax(dim=-1).item()
    class_weights = linear_head[predicted_class]
    I = classification_head.before_linear(I)
    weights, channels = torch.topk(
        class_weights * torch.nn.functional.relu(I).squeeze(0),
        k,
        dim=0,
        largest=True,
        sorted=True,
    )
    return channels.tolist(), weights, predicted_class


get_purity = {
    "argmax": calc_purity,
    "sum": calc_purity_sum,
}
