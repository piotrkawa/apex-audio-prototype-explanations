import os
import torchvision
from torch.utils.data import DataLoader, Dataset


def build_class_mapping(split_folder):
    class_dirs = sorted(os.listdir(split_folder))
    mapping = {}

    for idx, class_dir in enumerate(class_dirs):
        if not os.path.isdir(os.path.join(split_folder, class_dir)):
            continue

        image_list = os.listdir(os.path.join(split_folder, class_dir))
        if len(image_list) == 0:
            continue

        first_image = image_list[0]  # any image (they are symlinks)

        # resolve the symlink to original
        symlink_path = os.path.join(split_folder, class_dir, first_image)
        try:
            real_path = os.readlink(symlink_path)  # get the linked path
        except OSError:
            real_path = symlink_path

        breed_folder = os.path.basename(os.path.dirname(real_path))

        if "-" in breed_folder:  # stanford gods style
            name_part = breed_folder.split("-")[-1]
        # CUB-200 style
        elif "." in breed_folder:
            name_part = breed_folder.split(".", 1)[-1]
        else:
            name_part = breed_folder

        clean_name = name_part.replace("_", " ")

        mapping[idx] = clean_name

    return mapping


class PrototypesDataset(Dataset):
    def __init__(self, positive_prototypes, orig_dataloader, transform=None):
        self.prototypes_all = []
        self.orig_dataloader = orig_dataloader
        signs = [1]
        prots = [positive_prototypes]

        for s, prototypes_dict in zip(signs, prots):
            for c, prototypes in prototypes_dict.items():
                for i in prototypes:
                    self.prototypes_all.append((i, s, c))

        self.transform = transform

    def __len__(self):
        return len(self.prototypes_all)

    def __getitem__(self, idx):
        i, s, c = self.prototypes_all[idx]
        prototype = self.orig_dataloader.dataset[i][0]

        if self.transform:
            prototype = self.transform(prototype)

        return prototype, s, c


class IndexedDataset(torchvision.datasets.ImageFolder):
    def __init__(self, root, transform=None, class_mapping=None):
        super().__init__(root, transform=transform)
        self.class_mapping = class_mapping  # Save the mapping you pass

    def __getitem__(self, idx):
        image, label = super().__getitem__(idx)
        if self.class_mapping is not None:
            label = str(label + 1)
            class_name = self.class_mapping[label]  # Use your mapping
        else:
            class_name = self.classes[label]  # fallback (normal ImageFolder behavior)

        return image, label, class_name, idx


def get_dataloader_prototypes(
    positive_prototypes, orig_dataloader, batch_size=5, shuffle=True, num_workers=0
):
    dataset = PrototypesDataset(positive_prototypes, orig_dataloader)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )
    return dataloader


def get_dataloader(
    datapath,
    transform,
    batch_size,
    num_workers,
    pin_memory,
    split=None,
    class_mapping=None,
):
    dataset = IndexedDataset(
        root=os.path.join(datapath, split),
        transform=transform,
        class_mapping=class_mapping,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return dataloader
