import torch
from tqdm import tqdm
from apex.prototype_utils import (
    pixelwise_multiply,
    calc_purity,
    get_prototypes_purity,
    generate_prototypes,
)
from apex.data import get_dataloader_prototypes
import matplotlib.pyplot as plt
import numpy as np
import os


class Trainer:
    def __init__(
        self,
        model,
        dataloader,
        U_fn,
        dim,
        num_channels: int = 512,
        num_epochs: int = 10,
        batch_size: int = 2048,
        lr: float = 0.0001,
        device=None,
        purity_fn=calc_purity,
        purity_config: dict = None,
    ):
        self.model = model
        self.dataloader = dataloader
        self.U_fn = U_fn
        self.dim = dim
        self.device = next(model.parameters()).device if device is None else device
        self.purity_fn = purity_fn
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.num_channels = num_channels
        self.A = torch.nn.Parameter(torch.zeros(dim, dim, device=self.device))
        self.optimizer = torch.optim.Adam([self.A], lr=lr, weight_decay=1e-5)
        self.avg_purities = {"positive": []}
        self.loss_fn = None
        self.purity_config = purity_config

    def save_matrix(self, output_path, filename):
        os.makedirs(output_path, exist_ok=True)
        torch.save(self.A.detach().cpu(), os.path.join(output_path, filename))
        print(f"Matrix saved to {os.path.join(output_path, filename)}")

    def loss_fn_standard(self, P, U, k, **kwargs):
        transformed_P = pixelwise_multiply(P, U)

        match self.purity_config["purity_type"]:
            case "time":
                time = self.purity_fn(transformed_P, k, "time")
                return -time * self.purity_config["lambda_time"]
            case "frequency":
                frequency = self.purity_fn(transformed_P, k, "frequency")
                return -frequency * self.purity_config["lambda_frequency"]
            case "time_and_frequency":
                time = self.purity_fn(transformed_P, k, "time")
                frequency = self.purity_fn(transformed_P, k, "frequency")
                return -1 * (
                    time * self.purity_config["lambda_time"]
                    + frequency * self.purity_config["lambda_frequency"]
                )
            case "square":
                square = self.purity_fn(transformed_P, k, "square")
                return -square * self.purity_config["lambda_square"]

    def train_step(self, prototype_dataloader, **additional_arguments):
        for epoch in range(self.num_epochs):
            avg_purity = 0.0
            for batch_prototypes, signs, channels in tqdm(
                prototype_dataloader,
                total=len(prototype_dataloader),
                desc=f"Epoch {epoch}",
            ):
                batch_prototypes = batch_prototypes.to(self.device)
                signs = signs.to(self.device)
                channels = channels.to(self.device)

                with torch.no_grad():
                    I = signs.view(-1, 1, 1, 1) * self.model(batch_prototypes)

                loss = self.loss_fn(
                    I, self.U_fn(self.A), channels, signs=signs, **additional_arguments
                ).mean()
                avg_purity += -loss.item()
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

            avg_purity = avg_purity / len(prototype_dataloader)
            self.avg_purities["positive"].append(avg_purity)

            if (epoch + 1) % 10 == 0 or (epoch + 1) == self.num_epochs:
                print(
                    f"Epoch [{epoch + 1}/{self.num_epochs}], Average loss: {avg_purity:.4f}"
                )

        return self.U_fn(self.A)

    def train_standard(self, n_list):
        self.loss_fn = self.loss_fn_standard
        U = None
        channels_subset = range(self.dim)
        print("Standard training specified")
        n_list = [int(x) for x in n_list]
        print(f"Number of prototypes to use during training: {n_list}")
        for n in n_list:
            if n > 0:
                positive_prototypes = generate_prototypes(
                    self.model, self.dataloader, self.num_channels, n, U
                )
                prototype_dataloader = get_dataloader_prototypes(
                    positive_prototypes,
                    self.dataloader,
                    batch_size=self.batch_size,
                    shuffle=True,
                )
                print(f"Dataloader created. Starting train step for n={n}")
                U = self.train_step(prototype_dataloader)
        return U

    def plot_purity_over_epochs(self, output_path="./output"):
        os.makedirs(output_path, exist_ok=True)
        epochs = np.arange(0, len(self.avg_purities["positive"]))

        plt.figure(figsize=(10, 6))
        plt.plot(
            epochs, self.avg_purities["positive"], label="Positive Purity", color="blue"
        )
        plt.xlabel("Epoch")
        plt.ylabel("Average Purity")
        plt.title("Change in Average Purity Over Training")
        plt.legend()
        plt.grid(True)

        output_file = os.path.join(output_path, "purity_over_epochs.png")
        plt.savefig(output_file, bbox_inches="tight")
        plt.close()
        print(f"Purity plot saved to {output_file}")

    def get_train_fn(self):
        return self.train_standard
