import copy
import torch
from torch import Tensor, nn
from torchvision.models import (  # maxvit_t, MaxVit_T_Weights,
    DenseNet121_Weights, ResNet18_Weights,
    ResNet34_Weights, ResNet50_Weights, Swin_V2_S_Weights, ViT_B_16_Weights,
    ViT_B_32_Weights, ViT_H_14_Weights, ViT_L_16_Weights, ViT_L_32_Weights, densenet121,
    resnet18, resnet34, resnet50, swin_v2_s, vit_b_16, vit_b_32, vit_h_14,
    vit_l_16, vit_l_32)

from apex.prototype_utils import pixelwise_multiply
from transformers import AutoModel, AutoConfig, ConvNextForImageClassification


class ResNet(nn.Module):
    def __init__(self, weights, num_classes, device: str = "cuda"):
        super().__init__()
        self.device = device
        if weights is None:
            self.resnet = resnet18()
        else:
            self.resnet = resnet18(weights=weights)
        single_channel_convo = nn.Conv2d(in_channels=1, out_channels=64, kernel_size=7, stride=2, padding=3, bias=False)

        with torch.no_grad():
            single_channel_convo.weight[:] = self.resnet.conv1.weight.mean(dim=1, keepdim=True)

        self.resnet.conv1 = single_channel_convo
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        x = self.resnet(x)
        return x


class SpectrogramResNet(ResNet):
    def __init__(self, weights, num_classes, device: str = "cuda"):
        super().__init__(weights, num_classes, device)

    def forward(self, x: Tensor) -> Tensor:
        x = x.unsqueeze(1).to(self.device).float()
        x = self.resnet(x)
        return x


model_list = {
    "spectrogram_resnet": (SpectrogramResNet, ResNet18_Weights.DEFAULT, 512),
    "resnet18": (resnet18, ResNet18_Weights.DEFAULT, 512),
    "resnet34": (resnet34, ResNet34_Weights.DEFAULT, 512),
    "resnet50": (resnet50, ResNet50_Weights.DEFAULT, 2048),
    "vit_b_16": (vit_b_16, ViT_B_16_Weights.DEFAULT, 768),
    "vit_b_32": (vit_b_32, ViT_B_32_Weights.DEFAULT, 768),
    "vit_l_16": (vit_l_16, ViT_L_16_Weights.DEFAULT, 1024),
    "vit_l_32": (vit_l_32, ViT_L_32_Weights.DEFAULT, 1024),
    "vit_h_14": (vit_h_14, ViT_H_14_Weights.DEFAULT, 1280),
    "swin_v2_s": (swin_v2_s, Swin_V2_S_Weights.DEFAULT, 768),
    "AudioProtoPNet-1-BirdSet-XCL": ("DBD-research-group/AudioProtoPNet-1-BirdSet-XCL", None, 1024),
    "AudioProtoPNet-5-BirdSet-XCL": ("DBD-research-group/AudioProtoPNet-5-BirdSet-XCL", None, 1024),
    "AudioProtoPNet-10-BirdSet-XCL": ("DBD-research-group/AudioProtoPNet-10-BirdSet-XCL", None, 1024),
    "AudioProtoPNet-20-BirdSet-XCL": ("DBD-research-group/AudioProtoPNet-20-BirdSet-XCL", None, 1024),
    "convnext-base-224-22k": (ConvNextForImageClassification, None, 1024),
}

from torchvision.transforms.functional import InterpolationMode


def get_module(use_v2):
    # We need a protected import to avoid the V2 warning in case just V1 is used
    if use_v2:
        import torchvision.transforms.v2

        return torchvision.transforms.v2
    else:
        import torchvision.transforms

        return torchvision.transforms


class ClassificationPresetEval:
    def __init__(
            self,
            *,
            crop_size,
            resize_size=256,
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            interpolation=InterpolationMode.BILINEAR,
            backend="pil",
            use_v2=False,
    ):
        T = get_module(use_v2)
        transforms = []
        backend = backend.lower()
        if backend == "tensor":
            transforms.append(T.PILToTensor())
        elif backend != "pil":
            raise ValueError(f"backend can be 'tensor' or 'pil', but got {backend}")

        transforms += [
            T.Resize(resize_size, interpolation=interpolation, antialias=True),
            T.CenterCrop(crop_size),
        ]

        if backend == "pil":
            transforms.append(T.PILToTensor())

        transforms += [
            (
                T.ToDtype(torch.float, scale=True)
                if use_v2
                else T.ConvertImageDtype(torch.float)
            ),
            T.Normalize(mean=mean, std=std),
        ]

        if use_v2:
            transforms.append(T.ToPureTensor())

        self.transforms = T.Compose(transforms)

    def __call__(self, img):
        return self.transforms(img)


class ClassificationCropped:
    def __init__(
            self,
            *,
            resize_size=(224, 224),
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            interpolation=InterpolationMode.BILINEAR,
            use_v2=False,
    ):
        T = get_module(use_v2)

        if isinstance(resize_size, int):
            resize_size = (resize_size, resize_size)
        elif isinstance(resize_size, tuple) and len(resize_size) != 2:
            raise ValueError(f"{resize_size=} should be a tuple of size 2")
        else:
            raise ValueError("resize_size should be a tuple of size 2 or int")

        self.transforms = T.Compose(
            [
                T.Resize(resize_size, interpolation=interpolation, antialias=True),
                # T.ToTensor(),  # is deprecated
                T.PILToTensor(),
                T.ToDtype(torch.float, scale=True),
                T.Normalize(mean=mean, std=std),
            ]
        )

    def __call__(self, img):
        return self.transforms(img)


class ClassificationFull:
    def __init__(
            self,
            *,
            resize_size=(224, 224),
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            interpolation=InterpolationMode.BILINEAR,
            train=True,
            use_v2=False,
    ):
        T = get_module(use_v2)

        if isinstance(resize_size, int):
            resize_size = (resize_size, resize_size)
        elif isinstance(resize_size, tuple) and len(resize_size) != 2:
            raise ValueError(f"{resize_size=} should be a tuple of size 2")
        else:
            raise ValueError("resize_size should be a tuple of size 2 or int")

        transforms = []
        if train:
            transforms.extend(
                [T.RandomAffine(degrees=(-25, 25), shear=15), T.RandomHorizontalFlip()]
            )
        transforms.extend(
            [
                T.Resize(resize_size, interpolation=interpolation, antialias=True),
                # T.ToTensor(),  # is deprecated
                T.PILToTensor(),
                T.ToDtype(torch.float, scale=True),
                T.Normalize(mean=mean, std=std),
            ]
        )

        self.transforms = T.Compose(transforms)

    def __call__(self, img):
        return self.transforms(img)

import torch.nn.functional as F

class HFAudioProtoPNetBackbone(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        if x.ndim == 3:
            x = x.unsqueeze(1)

        out = self.model(x)

        return out.last_hidden_state
    

class HFConvNeXtBackbone(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.layernorm = list(list(model.children())[-2].children())[-1]
        self.eps = 1e-5

    def forward(self, x):
        if x.ndim == 3:
            x = x.unsqueeze(1)
        outputs = self.model(x, output_hidden_states=True)
        x = outputs.hidden_states[-1]
        
        x_pooled = x.mean([-2, -1])
        mu = x_pooled.mean(dim=1, keepdim=True)
        var = x_pooled.var(dim=1, keepdim=True, unbiased=False)
        sigma = (var + self.eps).sqrt()
        
        mu_broad = mu.view(-1, 1, 1, 1)
        sigma_broad = sigma.view(-1, 1, 1, 1)
        gamma = self.layernorm.weight.view(1, -1, 1, 1)
        bias = self.layernorm.bias.view(1, -1, 1, 1)
        y = ((x - mu_broad) / sigma_broad) * gamma + bias
        return y
    

def load_model(model_name, device="cuda", custom_weights_path=None, num_classes=1000, return_repr=True):
    if model_name not in model_list:
        raise ValueError(f"Invalid model name '{model_name}'. Supported models: {', '.join(model_list.keys())}")

    model_fn_or_id, weights, num_channels = model_list[model_name]

    if "AudioProtoPNet" in model_name:
        # Lazy load HuggingFace model using stored model ID
        hf_model_id = model_fn_or_id
        base_model = AutoModel.from_pretrained(hf_model_id, trust_remote_code=True).to(device)
        transform = ClassificationPresetEval(
            crop_size=224,
            resize_size=256,
            interpolation=InterpolationMode.BILINEAR,
        )
        model = HFAudioProtoPNetBackbone(base_model)
        return base_model, model, transform, num_channels
    elif "convnext-base-224-22k" in model_name:        
        state_dict = torch.load(custom_weights_path, map_location=device)
        new_state_dict = {}
        for key, value in state_dict.items():
                    new_key = key.replace("model.model.", "")
                    new_key = new_key.replace("model._orig_mod.model.", "")
                    new_state_dict[new_key] = value
        base_model = ConvNextForImageClassification.from_pretrained(
                "facebook/convnext-base-224-22k",
                num_labels=num_classes,
                num_channels=1,
                ignore_mismatched_sizes=True,
            )
        base_model.load_state_dict(new_state_dict, strict=False)
        model = HFConvNeXtBackbone(base_model)
        return base_model, model, None, num_channels
        
    model_fn = model_fn_or_id    
    if custom_weights_path:
        base_model = model_fn(weights=None, num_classes=num_classes).to(device)
        state_dict = torch.load(custom_weights_path, map_location=device)
        base_model.load_state_dict(state_dict)
    else:
        base_model = model_fn(weights=weights, num_classes=num_classes).to(device)

    if "spectrogram_resnet" in model_name:
        model = copy.deepcopy(base_model)
        model.resnet = torch.nn.Sequential(*list(base_model.resnet.children())[:-2])
    elif "resnet" in model_name:
        model = torch.nn.Sequential(*list(base_model.children())[:-2])
    elif "densenet" in model_name:
        model = DenseNetBackboneRelu(base_model)
    elif "vit" in model_name:
        model = ViTBackboneReshape(base_model, return_repr=return_repr)
    elif "swin" in model_name:
        model = torch.nn.Sequential(*list(base_model.children())[:-3]) 

    transform = weights.transforms() if weights is not None else ClassificationPresetEval(
        crop_size=224,
        resize_size=256,
        interpolation=InterpolationMode.BILINEAR,
    )

    return base_model, model, transform, num_channels


def get_modified_head(model, model_name, U=None):
    if model_name in ["spectrogram_resnet"]:
        return ModifiedHeadSpectrogramResnet(model, U)

    # All AudioProtoPNet-BirdSet-XCL variants use the same head
    elif model_name.startswith("AudioProtoPNet") and "BirdSet-XCL" in model_name:
        return ModifiedHeadAudioProtoPNetBirdSet(model, U)
    elif model_name in ["convnext-base-224-22k"]:
        return ModifiedHeadHFConvNeXt(model, U)
    elif model_name in ["resnet18", "resnet34", "resnet50"]:
        return ModifiedHeadResnet(model, U)
    elif "densenet" in model_name:
        return ModifiedHeadDenseNet(model, U)
    elif model_name in ["vit_b_16", "vit_b_32", "vit_l_16", "vit_l_32", "vit_h_14"]:
        return ModifiedHeadVit(model, U)
    elif model_name in ["swin_v2_s"]:
        return ModifiedHeadSwinTransformer(model, U)


class DenseNetBackboneRelu(torch.nn.Module):
    def __init__(self, model):
        super(DenseNetBackboneRelu, self).__init__()
        self.feature = torch.nn.Sequential(*list(model.children())[:-1])

    def forward(self, x):
        x = self.feature(x)
        x = torch.nn.functional.relu(x, inplace=True)
        return x


class ViTBackboneReshape(torch.nn.Module):
    def __init__(self, vit_model, return_repr=True):
        super(ViTBackboneReshape, self).__init__()
        self._process_input = vit_model._process_input
        self.encoder = vit_model.encoder
        self.hidden_dim = vit_model.hidden_dim
        self.img_size = vit_model.image_size
        self.patch_size = vit_model.patch_size
        self.grid_size = self.img_size // self.patch_size
        self.class_token = vit_model.class_token
        self.return_repr = return_repr

    def forward(self, x):
        x = self._process_input(x)
        B = x.shape[0]
        batch_class_token = self.class_token.expand(B, -1, -1)
        x = torch.cat([batch_class_token, x], dim=1)
        x = self.encoder(x)
        if self.return_repr:
            x = x[:, 1:, :]
            x = x.transpose(1, 2).reshape(B, self.hidden_dim, self.grid_size, self.grid_size)
        else:
            x = x[:, 0]
        return x


class ModifiedHeadHFConvNeXt(torch.nn.Module):
    def __init__(self, model, U=None, device="cuda"):
        super(ModifiedHeadHFConvNeXt, self).__init__()
        self.layernorm = list(list(model.children())[-2].children())[-1].to(device)
        fc = list(model.children())[-1].to(device)
        self.U = U
        if U is None:
            self.A = fc.weight
        else:
            self.A = fc.weight @ torch.inverse(self.U)
        self.b = fc.bias
        
    def _preprocess_input(self, x):
        if self.U is None:
            return x
        else:
            return pixelwise_multiply(x, self.U)

    def forward(self, x, f=None):
        x = self._preprocess_input(x)
        # layer norm
        x = x.mean([-2, -1])
        x = torch.flatten(x, 1)
        if f is None:
            A = self.A
            b = self.b
        else:
            A = torch.nn.functional.relu(self.A) @ f[1] - torch.nn.functional.relu(-self.A) @ f[-1]
            b = self.b
        return torch.nn.functional.linear(x, A, b)

    def before_linear(self, x):
        x = self._preprocess_input(x)
        x = x.mean([-2, -1])
        x = torch.flatten(x, 1)
        return x

class ModifiedHeadSpectrogramResnet(torch.nn.Module):
    def __init__(self, model, U=None, device="cuda"):
        super().__init__()
        self.avgpool = list(model.resnet.children())[-2].to(device)
        fc = list(model.resnet.children())[-1].to(device)
        self.U = U
        if U is None:
            self.A = fc.weight
        else:
            self.A = fc.weight @ torch.inverse(self.U)
        self.b = fc.bias

    def _preprocess_input(self, x):
        return pixelwise_multiply(x, self.U)

    def forward(self, x, f=None):
        x = self._preprocess_input(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        if f is None:
            A = self.A
            b = self.b
        else:
            A = torch.nn.functional.relu(self.A) @ f[1] - torch.nn.functional.relu(-self.A) @ f[-1]
            b = self.b
        return torch.nn.functional.linear(x, A, b)

    def before_linear(self, x):
        x = self._preprocess_input(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x


class ModifiedHeadResnet(torch.nn.Module):
    def __init__(self, model, U=None, device="cuda"):
        super().__init__()
        self.avgpool = list(model.children())[-2].to(device)
        fc = list(model.children())[-1].to(device)
        self.U = U
        if U is None:
            self.A = fc.weight
        else:
            self.A = fc.weight @ torch.inverse(self.U)
        self.b = fc.bias

    def _preprocess_input(self, x):
        return pixelwise_multiply(x, self.U)

    def forward(self, x, f=None):
        x = self._preprocess_input(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        if f is None:
            A = self.A
            b = self.b
        else:
            A = torch.nn.functional.relu(self.A) @ f[1] - torch.nn.functional.relu(-self.A) @ f[-1]
            b = self.b
        return torch.nn.functional.linear(x, A, b)

    def before_linear(self, x):
        x = self._preprocess_input(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x


class ModifiedHeadConvNeXt(torch.nn.Module):
    def __init__(self, model, U=None, device="cuda"):
        super(ModifiedHeadConvNeXt, self).__init__()
        self.avgpool = list(model.children())[-2].to(device)
        classifier = list(model.children())[-1].to(device)
        self.eps = model.classifier[0].eps
        self.gamma = model.classifier[0].weight
        self.beta = model.classifier[0].bias
        self.flatten = classifier[1]
        fc = classifier[2]
        self.U = U
        if U is None:
            self.A = fc.weight
        else:
            self.A = fc.weight @ torch.inverse(self.U)
        self.b = fc.bias

    def _layernorm(self, x):
        mean = torch.mean(x, dim=(1, 2, 3), keepdim=True)
        var = torch.var(
            x.mean(dim=(2, 3), keepdim=True), dim=(1), keepdim=True, unbiased=False
        )
        x = (
            torch.div(x - mean, torch.sqrt(var + self.eps))
            .mul(self.gamma.view(1, -1, 1, 1))
            .add(self.beta.view(1, -1, 1, 1))
        )
        return x

    def _preprocess_input(self, x):
        return pixelwise_multiply(x, self.U)

    def forward(self, x, f=None):
        x = self._preprocess_input(x)
        x = self.avgpool(x)
        x = self.flatten(x)
        if f is None:
            A = self.A
            b = self.b
        else:
            A = torch.nn.functional.relu(self.A) @ f[1] - torch.nn.functional.relu(-self.A) @ f[-1]
            b = self.b
        return torch.nn.functional.linear(x, A, b)

    def before_linear(self, x):
        x = self._preprocess_input(x)
        x = self.avgpool(x)
        x = self.flatten(x)
        return x


class ModifiedHeadAudioProtoPNetBirdSet(nn.Module):
    def __init__(self, model, U=None, device="cuda"):
        super().__init__()

        self.U = U
        self.model_backbone = model.backbone
        self.fc = model.last_layer.to(device)

        if U is None:
            self.A = self.fc.weight
        else:
            self.A = self.fc.weight @ torch.inverse(self.U)

        self.b = self.fc.bias


    def _preprocess_input(self, x):
        return pixelwise_multiply(x, self.U)

    def forward(self, x, f=None):
        x = self._preprocess_input(x)
        x = self.model_backbone(x)
        x = self.fc(x)
        if f is None:
            A = self.A
            b = self.b
        else:
            A = torch.nn.functional.relu(self.A) @ f[1] - torch.nn.functional.relu(-self.A) @ f[-1]
            b = self.b
        return torch.nn.functional.linear(x, A, b)

    def before_linear(self, x):
        x = self._preprocess_input(x)
        x = self.model_backbone(x)
        x = self.fc(x)
        return x


class ModifiedHeadDenseNet(torch.nn.Module):
    def __init__(self, model, U=None, device="cuda"):
        super(ModifiedHeadDenseNet, self).__init__()
        fc = model.classifier.to(device)
        self.U = U
        if U is None:
            self.A = fc.weight
        else:
            self.A = fc.weight @ torch.inverse(self.U)
        self.b = fc.bias

    def _preprocess_input(self, x):
        return pixelwise_multiply(x, self.U)

    def forward(self, x, f=None):
        x = self._preprocess_input(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        if f is None:
            A = self.A
            b = self.b
        else:
            A = torch.nn.functional.relu(self.A) @ f[1] - torch.nn.functional.relu(-self.A) @ f[-1]
            b = self.b
        return torch.nn.functional.linear(x, A, b)

    def before_linear(self, x):
        x = self._preprocess_input(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        return x


class ModifiedHeadVit(torch.nn.Module):
    def __init__(self, model, U=None, device="cuda"):
        super(ModifiedHeadVit, self).__init__()
        self.heads = model.heads
        self.A = model.heads[0].weight
        self.b = model.heads[0].bias

    def forward(self, x, f=None):
        return self.heads(x)

    def before_linear(self, x):
        return x


class ModifiedHeadSwinTransformer(torch.nn.Module):
    def __init__(self, model, U=None, device="cuda"):
        super(ModifiedHeadSwinTransformer, self).__init__()
        self.avgpool = list(model.children())[-3].to(device)
        self.flatten = list(model.children())[-2].to(device)
        fc = list(model.children())[-1].to(device)
        self.U = U
        if U is None:
            self.A = fc.weight
        else:
            self.A = fc.weight @ torch.inverse(self.U)
        self.b = fc.bias

    def _preprocess_input(self, x):
        return pixelwise_multiply(x, self.U)

    def forward(self, x, f=None):
        x = self._preprocess_input(x)
        x = self.avgpool(x)
        x = self.flatten(x)
        if f is None:
            A = self.A
            b = self.b
        else:
            A = torch.nn.functional.relu(self.A) @ f[1] - torch.nn.functional.relu(-self.A) @ f[-1]
            b = self.b
        return torch.nn.functional.linear(x, A, b)

    def before_linear(self, x):
        x = self._preprocess_input(x)
        x = self.avgpool(x)
        x = self.flatten(x)
        return x