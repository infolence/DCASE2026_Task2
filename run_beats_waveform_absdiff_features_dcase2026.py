import argparse
import os
import pickle

import torch
import torchaudio
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from beats.BEATs import BEATs, BEATsConfig
from src.datasets.prepare_dcase2026 import get_dcase2026


class StereoWaveformTransformDataset(Dataset):
    def __init__(self, file_list, label_list, machine_list, machine_name, transform="absdiff", audio_length=160000):
        self.file_list = [file for file, machine in zip(file_list, machine_list) if machine == machine_name]
        self.label_list = [label for label, machine in zip(label_list, machine_list) if machine == machine_name]
        self.transform = transform
        self.audio_length = audio_length
        print(f"Number of samples: {len(self)}")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, index):
        wave, sr = torchaudio.load(self.file_list[index])
        if sr != 16000:
            raise ValueError(f"Sample rate is not 16kHz: {sr}")
        if wave.size(0) < 2:
            wave = wave.repeat(2, 1)

        if self.transform == "absdiff":
            wave = torch.abs(wave[0] - wave[1])
        elif self.transform == "diff":
            wave = wave[0] - wave[1]
        elif self.transform == "sum":
            wave = wave[0] + wave[1]
        else:
            raise ValueError(f"Unsupported transform: {self.transform}")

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


def strip_mps_incompatible_weight_norm(model, device_name):
    if device_name != "mps":
        return
    pos_conv = getattr(getattr(model, "encoder", None), "pos_conv", None)
    if isinstance(pos_conv, torch.nn.Sequential) and len(pos_conv) > 0:
        try:
            torch.nn.utils.remove_weight_norm(pos_conv[0], name="weight")
        except ValueError:
            pass


def pool_features(features):
    bs = features.size(0)
    return features.reshape(bs, 62, 8, -1).mean(1)


def extract_feature_layers(model, x, device):
    x = x.to(device)
    padding_mask = torch.zeros(x.shape, device=device).bool()
    with torch.no_grad():
        _, _, attns = model.extract_features(x, padding_mask=padding_mask, need_weights=True, layer=11)
    layer_features = []
    for f_layer in attns[1:]:
        features = f_layer[0].transpose(0, 1)
        layer_features.append(pool_features(features).cpu().unsqueeze(0))
    return torch.cat(layer_features, 0)


def load_or_extract_features(model, dataset, split_name, machine_name, args, device):
    model_suffix = f"{args.model_name}_wav{args.transform}"
    save_path = os.path.join(
        f"{args.save_path}_{model_suffix}",
        f"temp_{args.dataset_name}_{split_name}",
    )
    os.makedirs(save_path, exist_ok=True)
    feature_path = os.path.join(save_path, f"{split_name}_{args.pooling}_{machine_name}.pkl")
    if os.path.exists(feature_path):
        with open(feature_path, "rb") as handle:
            return pickle.load(handle)

    dataloader = DataLoader(dataset, batch_size=args.batch_size, pin_memory=False)
    feature_layers = []
    for batch in tqdm(dataloader, f"| feature extraction | {split_name} | {machine_name} | wav{args.transform} |"):
        feature_layers.append(extract_feature_layers(model, batch["input"], device))
    feature_layers = torch.cat(feature_layers, 1).flatten(2)
    with open(feature_path, "wb") as handle:
        pickle.dump(feature_layers, handle)
    return feature_layers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", default="dcase2026")
    parser.add_argument("--train_split", default="train")
    parser.add_argument("--eval_split", default="test")
    parser.add_argument("--pooling", default="temporal")
    parser.add_argument("--save_path", default="train_features")
    parser.add_argument("--model_name", default="beats_ft1")
    parser.add_argument("--pretrained_model_dir", default=".")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--audio_length", type=int, default=160000)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--transform", default="absdiff", choices=["absdiff", "diff", "sum"])
    parser.add_argument("--machines", nargs="*", default=None)
    args = parser.parse_args()

    device = resolve_device(args.device)
    ckpt_path = os.path.join(args.pretrained_model_dir, "BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt1.pt")
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    cfg = BEATsConfig(checkpoint["cfg"])
    model = BEATs(cfg)
    model.load_state_dict(checkpoint["model"])
    strip_mps_incompatible_weight_norm(model, device.type)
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
            dataset = StereoWaveformTransformDataset(
                data["file_list"],
                data["label_list"],
                data["machine_names"],
                machine_name,
                transform=args.transform,
                audio_length=args.audio_length,
            )
            features = load_or_extract_features(model, dataset, split_name, machine_name, args, device)
            print(f"{split_name} {machine_name} wav{args.transform}: {tuple(features.shape)}")


if __name__ == "__main__":
    main()
