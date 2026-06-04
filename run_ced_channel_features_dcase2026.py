import argparse
import os
import pickle

import torch
import torchaudio
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

from src.datasets.prepare_dcase2026 import get_dcase2026


class StereoChannelDataset(Dataset):
    def __init__(self, file_list, label_list, machine_list, machine_name, channel, audio_length=160000):
        self.file_list = [file for file, machine in zip(file_list, machine_list) if machine == machine_name]
        self.label_list = [label for label, machine in zip(label_list, machine_list) if machine == machine_name]
        self.channel = channel
        self.audio_length = audio_length

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, index):
        wave, sr = torchaudio.load(self.file_list[index])
        if sr != 16000:
            raise ValueError(f"Sample rate is not 16kHz: {sr}")
        if wave.size(0) < 2:
            wave = wave.repeat(2, 1)
        wave = wave[self.channel]
        if wave.size(0) < self.audio_length:
            wave = torch.nn.functional.pad(wave, (0, self.audio_length - wave.size(0)))
        else:
            wave = wave[:self.audio_length]
        return {"input": wave, "label": torch.tensor([self.label_list[index]]).long()}


def resolve_device(device_name):
    if device_name == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device_name)


def pool_ced_features(features, pooling_feature):
    bs = features.size(0)
    if pooling_feature == "temporal":
        freq_bins = 4
        if features.size(1) % freq_bins != 0:
            return features.mean(1)
        return features.reshape(bs, freq_bins, -1, features.size(-1)).mean(2).flatten(1)
    if pooling_feature == "spectral":
        freq_bins = 4
        if features.size(1) % freq_bins != 0:
            return features.mean(1)
        return features.reshape(bs, freq_bins, -1, features.size(-1)).mean(1).flatten(1)
    return features.mean(1)


def extract_ced_feature_layers(model, feature_extractor, x, device, pooling_feature):
    captured_layers = []
    hooks = []

    def capture_layer(_, __, output):
        captured_layers.append(output.detach())

    for block in model.encoder.blocks:
        hooks.append(block.register_forward_hook(capture_layer))

    try:
        with torch.no_grad():
            inputs = feature_extractor(x.detach().cpu(), sampling_rate=16000, return_tensors="pt")
            inputs = {key: value.to(device) for key, value in inputs.items()}
            model(**inputs)
    finally:
        for hook in hooks:
            hook.remove()

    if not captured_layers:
        raise RuntimeError("CED feature extraction did not capture any transformer layer outputs.")

    return torch.cat([
        pool_ced_features(layer_output, pooling_feature).cpu().unsqueeze(0)
        for layer_output in captured_layers
    ], dim=0)


def load_or_extract_channel_features(model, feature_extractor, dataset, split_name, machine_name, channel, args, device):
    save_path = os.path.join(
        f"{args.save_path}_{args.model_name}_ch{channel + 1}",
        f"temp_{args.dataset_name}_{split_name}",
    )
    os.makedirs(save_path, exist_ok=True)
    feature_path = os.path.join(save_path, f"{split_name}_{args.pooling}_{machine_name}.pkl")
    if os.path.exists(feature_path) and not args.overwrite:
        with open(feature_path, "rb") as handle:
            return pickle.load(handle)

    dataloader = DataLoader(dataset, batch_size=args.batch_size, pin_memory=False)
    feature_layers = []
    for batch in tqdm(dataloader, f"| CED feature extraction | {split_name} | {machine_name} | ch{channel + 1} |"):
        feature_layers.append(extract_ced_feature_layers(model, feature_extractor, batch["input"], device, args.pooling))
    feature_layers = torch.cat(feature_layers, 1).flatten(2)
    with open(feature_path, "wb") as handle:
        pickle.dump(feature_layers, handle)
    return feature_layers


parser = argparse.ArgumentParser()
parser.add_argument("--dataset_name", type=str, default="dcase2026")
parser.add_argument("--train_split", type=str, default="train")
parser.add_argument("--eval_split", type=str, default="test")
parser.add_argument("--pooling", type=str, default="temporal")
parser.add_argument("--save_path", type=str, default="train_features")
parser.add_argument("--model_name", type=str, default="ced-tiny")
parser.add_argument("--pretrained_model_dir", type=str, default="pretrained/ced-tiny")
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--audio_length", type=int, default=160000)
parser.add_argument("--device", type=str, default="auto")
parser.add_argument("--machines", nargs="*", default=None)
parser.add_argument("--overwrite", action="store_true", default=False)
args = parser.parse_args()

device = resolve_device(args.device)
print(f"device used: {device}")
feature_extractor = AutoFeatureExtractor.from_pretrained(
    args.pretrained_model_dir,
    trust_remote_code=True,
    local_files_only=True,
)
model = AutoModelForAudioClassification.from_pretrained(
    args.pretrained_model_dir,
    trust_remote_code=True,
    local_files_only=True,
)
model.to(device)
model.eval()

datasets = get_dcase2026(args.train_split)
train_data = datasets["train"]
test_data = datasets[args.eval_split]
machine_names = sorted(set(train_data["machine_names"]))
if args.machines is not None:
    machine_names = [machine for machine in machine_names if machine in args.machines]

for machine_name in machine_names:
    print(f"class name: {machine_name}")
    for split_name, data in ((args.train_split, train_data), (args.eval_split, test_data)):
        for channel in (0, 1):
            dataset = StereoChannelDataset(
                data["file_list"],
                data["label_list"],
                data["machine_names"],
                machine_name,
                channel=channel,
                audio_length=args.audio_length,
            )
            features = load_or_extract_channel_features(
                model,
                feature_extractor,
                dataset,
                split_name,
                machine_name,
                channel,
                args,
                device,
            )
            print(f"{split_name} {machine_name} ch{channel + 1}: {tuple(features.shape)}")
