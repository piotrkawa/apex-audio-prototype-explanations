import random
import logging
import math
import os
import glob
import json
import pandas as pd
import numpy as np
import torch
import torchaudio
import librosa

from torch.utils.data import Dataset
from pathlib import Path
try:
    from birdset.datamodule import DatasetConfig
    from birdset.datamodule.birdset_datamodule import BirdSetDataModule
    from birdset.configs.datamodule_configs import DatasetConfig, LoadersConfig, LoaderConfig
    from birdset.datamodule.components.transforms import BirdSetTransformsWrapper, PreprocessingConfig
    from birdset.datamodule.pretrain_datamodule import PretrainDataModule
    import birdset
except ImportError:
    DatasetConfig = None
    BirdSetDataModule = None
    LoadersConfig = None
    LoaderConfig = None
    BirdSetTransformsWrapper = None
    PreprocessingConfig = None
    PretrainDataModule = None
    birdset = None
from transformers import AutoFeatureExtractor

from apex.audio_utils import convert_to_spectrogram

LOGGER = logging.getLogger(__name__)

SOX_SILENCE = [
    # trim all silence that is longer than 0.2s and louder than 1% volume (relative to the file)
    # from beginning and middle/end
    ["silence", "1", "0.2", "1%", "-1", "0.2", "1%"],
]


class SimpleAudioFakeDataset(Dataset):
    def __init__(
            self,
            subset,
            audio_config: dict,
            transform: None = None,
    ):
        self.transform = transform
        self.samples = pd.DataFrame()
        self.audio_config = audio_config

        self.subset = subset
        self.allowed_attacks = None
        self.partition_ratio = None
        self.seed = None

    def df2tuples(self):
        tuple_samples = []
        for i, elem in self.samples.iterrows():
            tuple_samples.append(
                (str(elem["path"]), elem["label"], elem["attack_type"])
            )

        self.samples = tuple_samples
        return self.samples

    def __getitem__(self, index) -> tuple[torch.Tensor, int, str, str, int]:
        sample = self.samples.iloc[index]

        path = str(sample["path"])
        label = sample["label"]
        attack_type = sample["attack_type"]
        if type(attack_type) != str and math.isnan(attack_type):
            attack_type = "N/A"

        waveform, sample_rate = torchaudio.load(
            path, normalize=self.audio_config["apply_normalization"]
        )

        waveform, sample_rate = apply_preprocessing(
            waveform=waveform,
            sample_rate=sample_rate,
            target_sample_rate=self.audio_config["sampling_rate"],
            trim_silences=self.audio_config["trim_silences"],
            apply_padding=self.audio_config["apply_padding"],
            target_frames_number=self.audio_config["frames_number"],
        )
        spectrogram = convert_to_spectrogram(audio=waveform)
        label = 1 if label == "spoof" else 0
        class_name = attack_type
        return torch.from_numpy(spectrogram), label, class_name, path, index

    def __len__(self):
        return len(self.samples)


class ASVSpoof2019LA(SimpleAudioFakeDataset):
    subsets = {"train": "train", "test": "eval", "valid": "dev"}

    protocol_folder_name = "ASVspoof2019_LA_cm_protocols"
    subset_dir_prefix = "ASVspoof2019_LA_"

    def __init__(self, path, audio_config, subset="train"):
        """
        Initialise object. Skip __init__ of ASVSpoofDataset doe to different
        logic, but follow SimpleAudioFakeDataset constructor.
        """
        super().__init__(subset, audio_config)
        self.path = path
        subset_name = self.subsets[subset]
        subset_dir = Path(self.path) / f"{self.subset_dir_prefix}{subset_name}"
        subset_protocol_path = self.get_protocol_path(subset_name)
        self.samples = self.read_protocol(subset_dir, subset_protocol_path)

    def get_protocol_path(self, subset):
        paths = list((Path(self.path) / self.protocol_folder_name).glob("*.txt"))
        for path in paths:
            if subset in Path(path).stem:
                return path

    def read_protocol(self, subset_dir, protocol_path):
        samples = {
            "user_id": [],
            "sample_name": [],
            "attack_type": [],
            "label": [],
            "path": [],
        }

        real_samples = []
        fake_samples = []
        with open(protocol_path, "r") as file:
            for line in file:
                attack_type = line.strip().split(" ")[3]

                if attack_type == "-":
                    real_samples.append(line)
                else:
                    fake_samples.append(line)

        for line in fake_samples:
            samples = self.add_line_to_samples(samples, line, subset_dir)

        for line in real_samples:
            samples = self.add_line_to_samples(samples, line, subset_dir)

        return pd.DataFrame(samples)

    @staticmethod
    def add_line_to_samples(samples, line, subset_dir):
        user_id, sample_name, _, attack_type, label = line.strip().split(" ")
        samples["user_id"].append(user_id)
        samples["sample_name"].append(sample_name)
        samples["attack_type"].append(attack_type)
        samples["label"].append(label)

        assert (subset_dir / "flac" / f"{sample_name}.flac").exists()
        samples["path"].append(subset_dir / "flac" / f"{sample_name}.flac")

        return samples


def apply_preprocessing(
        waveform,
        sample_rate: int,
        target_sample_rate: int,
        trim_silences: bool,
        apply_padding: bool,
        target_frames_number: int,
):
    if sample_rate != target_sample_rate:
        waveform, sample_rate = resample_wave(waveform, sample_rate, target_sample_rate)

    # Stereo to mono
    if waveform.dim() > 1 and waveform.shape[0] > 1:
        waveform = waveform[:1, ...]

    if trim_silences:
        waveform, sample_rate = apply_trim(waveform, sample_rate)

    if apply_padding:
        waveform = apply_pad(waveform, target_frames_number)

    return waveform, sample_rate


def resample_wave(waveform, sample_rate, target_sample_rate):
    waveform, sample_rate = torchaudio.sox_effects.apply_effects_tensor(
        waveform, sample_rate, [["rate", f"{target_sample_rate}"]]
    )
    return waveform, sample_rate


def apply_trim(waveform, sample_rate):
    (
        waveform_trimmed,
        sample_rate_trimmed,
    ) = torchaudio.sox_effects.apply_effects_tensor(waveform, sample_rate, SOX_SILENCE)

    if waveform_trimmed.size()[1] > 0:
        waveform = waveform_trimmed
        sample_rate = sample_rate_trimmed

    return waveform, sample_rate


def apply_pad(waveform, cut):
    """Pad wave by repeating signal until `cut` length is achieved."""
    waveform = waveform.squeeze(0)
    waveform_len = waveform.shape[0]

    if waveform_len >= cut:
        return waveform[:cut]

    # need to pad
    num_repeats = int(cut / waveform_len) + 1
    padded_waveform = torch.tile(waveform, (1, num_repeats))[:, :cut][0]

    return padded_waveform


class BirdsOriginalDataset(Dataset):
    def __init__(
            self,
            root_dir: str,
            subset: str,
            audio_config: dict,
            dataset_config: dict,
    ):
        super().__init__()
        self.subset = subset
        self.audio_config = audio_config
        self.dataset_config = dataset_config
        if subset == "train" or subset == "val":
            hf_name = 'XCM'
            datamodule_class = PretrainDataModule
        else:
            hf_name = dataset_config["dataset_name"]
            datamodule_class = BirdSetDataModule
        
        self.data_module = datamodule_class(
            dataset=DatasetConfig(
                data_dir=root_dir,
                hf_path="DBD-research-group/BirdSet",
                hf_name=hf_name,
                val_split=self.dataset_config["val_split"],
                task="multilabel",
                classlimit=500,
                eventlimit=1,
                sample_rate=32000,
            ),
            loaders=LoadersConfig(
                train=LoaderConfig(
                    batch_size=self.dataset_config["batch_size"],
                    num_workers=self.dataset_config["num_workers"],
                    pin_memory=self.dataset_config["pin_memory"],
                ),
                valid=LoaderConfig(
                    batch_size=self.dataset_config["batch_size"],
                    num_workers=self.dataset_config["num_workers"],
                    pin_memory=self.dataset_config["pin_memory"],
                ),
                test=LoaderConfig(
                    batch_size=self.dataset_config["batch_size"],
                    num_workers=self.dataset_config["num_workers"],
                    pin_memory=self.dataset_config["pin_memory"],
                ),
            ),
            transforms=BirdSetTransformsWrapper(
                task="multilabel",
                sample_rate=32000,
                model_type=self.dataset_config.get("data_type", "waveform"),
            ),
        )
        self.data_module.prepare_data()
        if subset == "train" or subset == "val":
            self.data_module.setup(stage="fit")
        else:
            self.data_module.setup(stage="test")

        # Load ID mapping once during initialization
        dataset_name = hf_name
        map_prefix = dataset_name[:3]
        mapping_dir = Path("ebird_codes_XCL-ids")
        mapping_file = next(mapping_dir.glob(f"{map_prefix}*_new.json"), None)

        if mapping_file is None:
            raise FileNotFoundError(
                f"No mapping file found for dataset '{dataset_name}' "
                f"(prefix: '{map_prefix}') in directory '{mapping_dir}'"
            )
        with open(mapping_file, "r") as f:
            id_mapping = json.load(f)
        self.id_mapping = {int(k): v for k, v in id_mapping.items()}
        # Load id2label mapping for visualization purposes
        mapping_dir = Path("ebird_codes_XCL-ids")
        mapping_file = next(mapping_dir.glob(f"XCL_ebird_codes.json"), None)
        if mapping_file is None:
            raise FileNotFoundError(
                f"No mapping file found for dataset '{dataset_name}' "
                f"(prefix: '{map_prefix}') in directory '{mapping_dir}'"
            )
        with open(mapping_file, "r") as f:
            id_mapping = json.load(f)
        self.id2label = {int(k): v for k, v in id_mapping['id2label'].items()}
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(
            f"DBD-research-group/AudioProtoPNet-5-BirdSet-XCL", trust_remote_code=True)
        

    def __len__(self):
        match self.subset:
            case "train":
                return len(self.data_module.train_dataset)
            case "val":
                return len(self.data_module.val_dataset)
            case "test":
                return len(self.data_module.test_dataset)
            case _:
                raise ValueError(f"Unknown subset: {self.subset}")

    def __getitem__(self, index) -> tuple[torch.Tensor, int, str, str, int]:
        match self.subset:
            case "train":
                sample = self.data_module.train_dataset[index]
            case "val":
                sample = self.data_module.val_dataset[index]
            case "test":
                sample = self.data_module.test_dataset[index]
            case _:
                raise ValueError(f"Unknown subset: {self.subset}")

        audio = sample["input_values"]
        if self.dataset_config.get("data_type", "waveform") == "vision":
            spectrogram = audio
        else:
            spectrogram = self.feature_extractor(audio, padding="max_length", return_tensors="pt")
        return spectrogram.squeeze(0), sample["labels"], audio, sample["paths"], index


class BirdsManualDataset(Dataset):
    def __init__(
            self,
            root_dir: str,
            subset: str,
            audio_config: dict,
            oversample: bool = False,
            undersample: bool = False,
            reduced_number: int | None = None,
    ):
        super().__init__()
        self.root_dir = Path(root_dir) / subset
        assert self.root_dir.exists(), f"Root directory {self.root_dir} does not exist"
        self.audio_config = audio_config
        self.samples = self.get_samples(self.root_dir)

        if oversample:
            self.oversample_dataset()

        if reduced_number:
            self.samples = self.samples.sample(min(len(self.samples), reduced_number))

    def get_samples(self, root_dir):
        samples = (
                list(root_dir.rglob("*.wav"))
                + list(root_dir.rglob("*.mp3"))
                + list(root_dir.rglob("*.flac"))
        )
        data = {
            "path": [],
            "label": [],
            "sample_name": [],
        }
        for x in samples:
            data["path"].append(x)
            data["sample_name"].append(x.name)
            data["label"].append(int(x.parent.name))

        samples = pd.DataFrame(data)
        return samples

    def __getitem__(self, index) -> list:
        sample = self.samples.iloc[index]

        path = str(sample["path"])
        label = sample["label"]

        waveform, sample_rate = torchaudio.load(
            path, normalize=self.audio_config["apply_normalization"]
        )
        waveform, sample_rate = apply_preprocessing(
            waveform=waveform,
            sample_rate=sample_rate,
            target_sample_rate=self.audio_config["sampling_rate"],
            trim_silences=self.audio_config["trim_silences"],
            apply_padding=self.audio_config["apply_padding"],
            target_frames_number=self.audio_config["frames_number"],
        )

        spectrogram = convert_to_spectrogram(audio=waveform)

        return torch.from_numpy(spectrogram), label, None, path, index

    def __len__(self):
        return len(self.samples)

    def oversample_dataset(self):
        """Oversample the dataset by repeating samples up to the number of the most populated class."""
        label_counts = self.samples["label"].value_counts()
        max_count = label_counts.max()

        oversampled_samples = []

        for label in label_counts.index:
            label_samples = self.samples[self.samples["label"] == label]
            current_count = len(label_samples)

            if current_count < max_count:
                # Calculate how many times to repeat
                repeat_factor = max_count // current_count
                remainder = max_count % current_count

                # Repeat the samples
                repeated_samples = pd.concat(
                    [label_samples] * repeat_factor, ignore_index=True
                )

                # Add remainder samples
                if remainder > 0:
                    additional_samples = label_samples.sample(
                        n=remainder, replace=True, random_state=42
                    )
                    repeated_samples = pd.concat(
                        [repeated_samples, additional_samples], ignore_index=True
                    )

                oversampled_samples.append(repeated_samples)
            else:
                oversampled_samples.append(label_samples)

        self.samples = pd.concat(oversampled_samples, ignore_index=True)


class VADDetectionDataset(Dataset):
    def __init__(
            self,
            root_dir: str,
            subset: str,
            audio_config: dict,
            scenarios: list[
                str
            ],  # full_ambient, full_silence, full_speech, speech_with_ambient, speech_with_silence
            oversample: bool = False,
            undersample: bool = False,
            reduced_number: int | None = None,
            return_meta: bool = False,
    ):
        super().__init__()
        self.scenarios = scenarios
        self.audio_config = audio_config
        self.root_dir = Path(root_dir) / subset

        self.samples = self.get_samples(self.root_dir, scenarios)
        print("Found samples: ", len(self.samples))
        if oversample:
            self.oversample_dataset()
        elif undersample:
            self.undersample_dataset()

        if reduced_number:
            LOGGER.info(f"Using reduced number of samples - {reduced_number}!")
            self.samples = self.samples.sample(
                min(len(self.samples), reduced_number),
                random_state=42,
            )

    def get_samples(self, root_dir, scenarios):
        samples = (
                list(root_dir.rglob("*.wav"))
                + list(root_dir.rglob("*.mp3"))
                + list(root_dir.rglob("*.flac"))
        )
        data = {
            "path": [],
            "label": [],
            "scenario": [],
        }
        for x in samples:
            data["path"].append(x)
            data["label"].append(x.parent.parent.name)
            data["scenario"].append(x.parent.name)

        samples = pd.DataFrame(data)
        # filter out scenarios not in self.scenarios
        samples = samples[samples["scenario"].isin(scenarios)]

        return samples

    def oversample_dataset(self):
        samples = self.samples.groupby(by=["label"])
        bona_length = len(samples.groups["speech"])
        spoof_length = len(samples.groups["silence"])

        diff_length = spoof_length - bona_length

        if diff_length < 0:
            raise NotImplementedError

        if diff_length > 0:
            speech = samples.get_group("speech").sample(diff_length, replace=True)
            self.samples = pd.concat([self.samples, speech], ignore_index=True)

    def undersample_dataset(self):
        samples = self.samples.groupby(by=["label"])
        bona_length = len(samples.groups["speech"])
        spoof_length = len(samples.groups["silence"])

        if spoof_length < bona_length:
            speech = samples.get_group("speech").sample(spoof_length, replace=True)
            self.samples = pd.concat(
                [speech, samples.get_group("silence")], ignore_index=True
            )
        elif spoof_length > bona_length:
            silence = samples.get_group("silence").sample(bona_length, replace=True)
            self.samples = pd.concat(
                [samples.get_group("speech"), silence], ignore_index=True
            )
        else:
            print("No undersampling needed - same number of bonafides and spoofs!")

    def __getitem__(self, index) -> list:
        sample = self.samples.iloc[index]

        path = str(sample["path"])
        label = sample["label"]
        scenario = sample["scenario"]

        waveform, sample_rate = torchaudio.load(
            path, normalize=self.audio_config["apply_normalization"]
        )
        waveform, sample_rate = apply_preprocessing(
            waveform=waveform,
            sample_rate=sample_rate,
            target_sample_rate=self.audio_config["sampling_rate"],
            trim_silences=self.audio_config["trim_silences"],
            apply_padding=self.audio_config["apply_padding"],
            target_frames_number=self.audio_config["frames_number"],
        )

        if label == "silence":
            label = 0
        elif label == "speech":
            label = 1
        else:
            raise ValueError(f"Unknown label: {label}")

        spectrogram = convert_to_spectrogram(audio=waveform)

        return torch.from_numpy(spectrogram), label, scenario, path, index

    def __len__(self):
        return len(self.samples)


class WaveFakeDataset(SimpleAudioFakeDataset):
    """
    A handler for WaveFake dataset. WaveFake contains also JSUT samples, but let's stick to LJSpeech ones.
    When initializing the class, path should point to the root dir of the datasets dir.
    """

    fake_data_path = "WaveFake/generated_audio"
    ljspeech_real_data_path = "LJSpeech-1.1/wavs"

    def __init__(
            self, path, subset="train", subset_splits=[0.8, 0.1, 0.1], transform=None
    ):
        super().__init__(subset, transform)
        self.path = Path(path)
        self.subset_splits = subset_splits

        self.fold_subset = subset

        # Get all WaveFake samples and filter out JSUT ones (Japanese samples) & TTS samples
        # located in common_voices_prompts_from_conformer_fastspeech2_pwg_ljspeech
        fake_samples = self.get_fake_samples()
        LOGGER.info(
            f"[wavefake] After filtering out JSUT samples: {len(fake_samples)} fake samples"
        )
        # Get all LJSpeech samples
        real_samples = self.get_real_samples()

        random.seed(42)
        train_ratio, dev_ratio, _ = self.subset_splits
        train_indices = int(len(real_samples) * train_ratio)
        dev_indices = int(len(real_samples) * (train_ratio + dev_ratio))

        train_names, dev_names, test_names = np.array_split(
            real_samples["sample_name"], [train_indices, dev_indices]
        )

        # Check for overlaps
        overlap_train_test = set(train_names) & set(test_names)
        overlap_train_valid = set(train_names) & set(dev_names)
        overlap_test_valid = set(test_names) & set(dev_names)

        if overlap_train_test or overlap_train_valid or overlap_test_valid:
            print(
                "Dataset overlap detected!\n"
                "Train/Test overlap: %d\n"
                "Train/Valid overlap: %d\n"
                "Test/Valid overlap: %d",
                len(overlap_train_test),
                len(overlap_train_valid),
                len(overlap_test_valid),
            )
            raise ValueError(
                "Overlap detected between dataset splits. Please check your data partitioning."
            )
        else:
            print("No overlap detected between train, test, and valid datasets.")

        if subset == "train":
            fake_samples = fake_samples[
                fake_samples["source_sample_name"].isin(train_names)
            ]
            real_samples = real_samples[real_samples["sample_name"].isin(train_names)]
        elif subset == "dev":
            fake_samples = fake_samples[
                fake_samples["source_sample_name"].isin(dev_names)
            ]
            real_samples = real_samples[real_samples["sample_name"].isin(dev_names)]
        elif subset == "test":
            fake_samples = fake_samples[
                fake_samples["source_sample_name"].isin(test_names)
            ]
            real_samples = real_samples[real_samples["sample_name"].isin(test_names)]
        else:
            raise ValueError(f"Unknown subset: {subset}")

        self.samples = pd.concat([fake_samples, real_samples], ignore_index=True)

    def get_fake_samples(self):
        samples = {
            "user_id": [],
            "sample_name": [],
            "attack_type": [],
            "label": [],
            "path": [],
        }
        samples_list = list((self.path / self.fake_data_path).rglob("*.wav"))
        LOGGER.info(f"[wavefake]Found {len(samples_list)} fake samples")

        for sample in samples_list:
            samples["user_id"].append(None)
            samples["sample_name"].append(Path(sample.parent.name) / sample.name)
            samples["attack_type"].append(sample.parent.name)
            samples["label"].append("fake")
            samples["path"].append(sample)

        samples = pd.DataFrame(samples)
        samples = samples[~samples["attack_type"].str.contains("jsut")]
        samples = samples[
            ~samples["attack_type"].str.contains(
                "common_voices_prompts_from_conformer_fastspeech2_pwg_ljspeech"
            )
        ]
        samples["source_sample_name"] = samples["sample_name"].apply(
            lambda x: x.stem.replace("_generate", "").replace("_gen", "") + ".wav"
        )

        return samples

    def get_real_samples(self):
        samples = {
            "user_id": [],
            "sample_name": [],
            "attack_type": [],
            "label": [],
            "path": [],
        }

        samples_list = list((self.path / self.ljspeech_real_data_path).glob("*.wav"))

        for sample in samples_list:
            samples["user_id"].append(None)
            samples["sample_name"].append(sample.name)
            samples["attack_type"].append("-")
            samples["label"].append("real")
            samples["path"].append(sample)

        return pd.DataFrame(samples)

    @staticmethod
    def get_attack_from_path(path):
        folder_name = path.parents[0].relative_to(path.parents[1])
        return str(folder_name).split("_", maxsplit=1)[-1]


class WaveFakeDatasetNew(Dataset):
    def __init__(self, path, subset, name):
        super().__init__()
        self.subset = subset
        ljspeech_dir = os.path.join(path, "LJSpeech-1.1", "wavs")
        wavefake_dir = os.path.join(path, "wavefake", f"ljspeech_{name}")
        if not os.path.exists(ljspeech_dir):
            raise FileNotFoundError(f"LJSpeech directory not found at {ljspeech_dir}")

        real_files = glob.glob(os.path.join(ljspeech_dir, "*.wav"))
        real_ids = [os.path.splitext(os.path.basename(f))[0] for f in real_files]
        real_ids.sort()

        test_ids = real_ids[:1000]
        val_ids = real_ids[1000:2000]
        train_ids = real_ids[2000:]

        data_splits = {
            "train": train_ids,
            "val": val_ids,
            "test": test_ids
        }

        self.dataset_dict = {}

        for split_name, ids in data_splits.items():
            audio_paths = []
            labels = []
            for file_id in ids:
                real_path = os.path.join(ljspeech_dir, f"{file_id}.wav")
                audio_paths.append(real_path)
                labels.append(torch.Tensor([0,1]))  # 1 for Real
                if os.path.exists(os.path.join(wavefake_dir, f"{file_id}_gen.wav")):
                    fake_path = os.path.join(wavefake_dir, f"{file_id}_gen.wav")
                elif os.path.exists(os.path.join(wavefake_dir, f"{file_id}_generated.wav")):
                    fake_path = os.path.join(wavefake_dir, f"{file_id}_generated.wav")
                else:
                    fake_path = os.path.join(wavefake_dir, f"{file_id}.wav")
                audio_paths.append(fake_path)
                labels.append(torch.Tensor([1,0]))  # 0 for Fake
            self.dataset_dict[split_name] = {"audio": audio_paths, "labels": labels}

        self.feature_extractor = AutoFeatureExtractor.from_pretrained(
            f"DBD-research-group/AudioProtoPNet-5-BirdSet-XCL", trust_remote_code=True)
        self.id_mapping = {0:0, 1:1}
        self.id2label = {0: "Fake", 1: "Real"}

    def __len__(self):
        match self.subset:
            case "train":
                return len(self.dataset_dict["train"]["audio"])
            case "val":
                return len(self.dataset_dict["val"]["audio"])
            case "test":
                return len(self.dataset_dict["test"]["audio"])

    def __getitem__(self, index):
        match self.subset:
            case "train":
                audio_path = self.dataset_dict["train"]["audio"][index]
                label = self.dataset_dict["train"]["labels"][index]
            case "val":
                audio_path = self.dataset_dict["val"]["audio"][index]
                label = self.dataset_dict["val"]["labels"][index]
            case "test":
                audio_path = self.dataset_dict["test"]["audio"][index]
                label = self.dataset_dict["test"]["labels"][index]
        audio, sample_rate = librosa.load(audio_path, sr=32_000)
        spectrogram = self.feature_extractor(audio, padding="max_length", return_tensors="pt")
        return spectrogram.squeeze(0), label, 0, audio_path, index


if __name__ == "__main__":
    audio_config = {
        "sampling_rate": 32_000,
        "apply_normalization": True,
        "trim_silences": True,
        "apply_padding": True,
        "frames_number": 160_000,
    }
    BirdsDataset(
        root_dir="DATASETS/HSN_dataset", subset="train", audio_config=audio_config
    )

    # root_dir = "/home/piotr/work/REPOS/audio-EPIC/datasets"
    # subset = "train"
    # train_dataset = WaveFakeDataset(path=root_dir, subset=subset)
