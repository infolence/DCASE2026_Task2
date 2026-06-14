import argparse
import os
import pickle
import re
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchaudio
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


def resolve_device(device_name):
    if device_name == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device_name)


def clear_device_cache(device):
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def list_wavs(directory):
    return sorted(Path(directory).glob("*.wav"))


def section_id_from_name(path):
    match = re.search(r"section_([0-9][0-9])", Path(path).name)
    if not match:
        raise ValueError(f"Cannot find section id in filename: {path}")
    return match.group(1)


def load_submission_data(additional_dir, evaluation_dir, selected_machines=None):
    additional_dir = Path(additional_dir)
    evaluation_dir = Path(evaluation_dir)
    machines = sorted(
        set(path.name for path in additional_dir.iterdir() if path.is_dir())
        & set(path.name for path in evaluation_dir.iterdir() if path.is_dir())
    )
    if not machines:
        raise ValueError(f"No common machines found in {additional_dir} and {evaluation_dir}")
    if selected_machines is not None:
        selected_machines = set(selected_machines)
        machines = [machine for machine in machines if machine in selected_machines]
        if not machines:
            raise ValueError(f"No selected machines found. Requested: {sorted(selected_machines)}")

    data = {}
    for machine in machines:
        train_files = list_wavs(additional_dir / machine / "train")
        eval_files = list_wavs(evaluation_dir / machine / "test")
        if not train_files:
            raise ValueError(f"No training wav files for {machine}")
        if not eval_files:
            raise ValueError(f"No evaluation wav files for {machine}")
        train_domains = np.array(["source" if "_source_" in path.name else "target" for path in train_files])
        sections = sorted(set(section_id_from_name(path) for path in eval_files))
        data[machine] = {
            "train_files": train_files,
            "train_domains": train_domains,
            "eval_files": eval_files,
            "sections": sections,
        }
    return data


class SubmissionAudioDataset(Dataset):
    def __init__(self, file_list, mode="mono", audio_length=160000):
        self.file_list = list(file_list)
        self.mode = mode
        self.audio_length = audio_length

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, index):
        wave, sr = torchaudio.load(str(self.file_list[index]))
        if sr != 16000:
            raise ValueError(f"Sample rate is not 16 kHz for {self.file_list[index]}: {sr}")
        if wave.ndim == 1:
            wave = wave.unsqueeze(0)
        if wave.size(0) < 2:
            wave = wave.repeat(2, 1)

        if self.mode == "mono":
            wave = wave.mean(dim=0)
        elif self.mode == "ch1":
            wave = wave[0]
        elif self.mode == "ch2":
            wave = wave[1]
        else:
            raise ValueError(f"Unsupported audio mode: {self.mode}")

        if wave.size(0) < self.audio_length:
            wave = torch.nn.functional.pad(wave, (0, self.audio_length - wave.size(0)))
        else:
            wave = wave[: self.audio_length]
        return {"input": wave, "filename": self.file_list[index].name}


def calc_dist_matrix(x, y):
    x = torch.flatten(x, 1).float()
    y = torch.flatten(y, 1).float()
    x_norm = (x**2).sum(dim=1, keepdim=True)
    y_norm = (y**2).sum(dim=1, keepdim=True).T
    return torch.sqrt(torch.clamp(x_norm + y_norm - 2 * x @ y.T, min=0.0))


def build_single_graph_memory(H, k_graph=5, alpha=0.2):
    H = torch.flatten(H, 1).float()
    num_nodes = H.size(0)
    if num_nodes <= 1:
        return H

    k_graph = min(k_graph, num_nodes - 1)
    graph_features = torch.nn.functional.normalize(H, p=2, dim=1)
    similarity = graph_features @ graph_features.T
    similarity.fill_diagonal_(-torch.inf)
    knn_indexes = torch.topk(similarity, k=k_graph, dim=1, largest=True).indices

    adjacency = torch.zeros(num_nodes, num_nodes, dtype=H.dtype, device=H.device)
    adjacency.scatter_(1, knn_indexes, 1.0)
    adjacency = ((adjacency + adjacency.T) > 0).to(dtype=H.dtype)
    adjacency = adjacency + torch.eye(num_nodes, dtype=H.dtype, device=H.device)

    degree = adjacency.sum(dim=1).clamp_min(torch.finfo(H.dtype).eps)
    degree_inv_sqrt = degree.pow(-0.5)
    A_norm = degree_inv_sqrt[:, None] * adjacency * degree_inv_sqrt[None, :]
    return (1 - alpha) * H + alpha * (A_norm @ H)


def attach_test_to_refined_memory(test_features, source_memory, target_memory, k_attach=1, alpha=0.3):
    test_features = torch.flatten(test_features, 1).float()
    memory = torch.cat([source_memory, target_memory], dim=0).float()
    if memory.size(0) == 0 or k_attach <= 0 or alpha <= 0:
        return test_features

    k_attach = min(k_attach, memory.size(0))
    test_graph_features = torch.nn.functional.normalize(test_features, p=2, dim=1)
    memory_graph_features = torch.nn.functional.normalize(memory, p=2, dim=1)
    similarity = test_graph_features @ memory_graph_features.T
    _, neighbor_indexes = torch.topk(similarity, k=k_attach, dim=1, largest=True)
    neighbor_features = memory[neighbor_indexes].mean(dim=1)
    return (1 - alpha) * test_features + alpha * neighbor_features


def compute_memory_density(memory, k_density=3):
    memory = torch.flatten(memory, 1).float()
    num_nodes = memory.size(0)
    if num_nodes <= 1:
        return torch.ones(num_nodes, dtype=memory.dtype, device=memory.device)

    k_density = min(k_density, num_nodes - 1)
    dist = calc_dist_matrix(memory, memory)
    dist.fill_diagonal_(torch.inf)
    nearest_dist, _ = torch.topk(dist, k=k_density, dim=1, largest=False)
    return nearest_dist.mean(dim=1)


def memory_knn_score(test_features, memory, density, top_k=1, density_gamma=0.5):
    dist = calc_dist_matrix(test_features, memory)
    topk_dist, topk_indexes = torch.topk(dist, k=top_k, dim=1, largest=False)
    topk_density = density[topk_indexes].clamp_min(torch.finfo(topk_dist.dtype).eps)
    return (topk_dist / topk_density.pow(density_gamma)).mean(1)


def graph_density_score(
    train_features,
    eval_features,
    source_indexes,
    target_indexes,
    graph_k=5,
    graph_alpha=0.2,
    top_k=1,
    test_attach_k=1,
    test_attach_alpha=0.3,
    density_k=3,
    density_gamma=0.5,
):
    source_memory = build_single_graph_memory(train_features[source_indexes], graph_k, graph_alpha)
    target_memory = build_single_graph_memory(train_features[target_indexes], graph_k, graph_alpha)
    eval_features = attach_test_to_refined_memory(
        eval_features,
        source_memory,
        target_memory,
        k_attach=test_attach_k,
        alpha=test_attach_alpha,
    )

    joint_memory = torch.cat([source_memory, target_memory], dim=0)
    joint_density = compute_memory_density(joint_memory, k_density=density_k)
    source_density = joint_density[: source_memory.size(0)]
    target_density = joint_density[source_memory.size(0):]

    source_score = memory_knn_score(eval_features, source_memory, source_density, top_k, density_gamma)
    target_score = memory_knn_score(eval_features, target_memory, target_density, top_k, density_gamma)
    return np.minimum(source_score.cpu().numpy(), target_score.cpu().numpy())


def zscore(values):
    values = np.asarray(values, dtype=float)
    return (values - values.mean()) / (values.std() + np.finfo(float).eps)


def aggregate_layer_scores(layer_scores, strategy="mean", layer_index=None):
    layer_scores = np.asarray(layer_scores, dtype=float)
    if strategy == "mean":
        return layer_scores.mean(axis=0)
    if strategy == "last":
        return layer_scores[-1]
    if strategy == "index":
        if layer_index is None:
            raise ValueError("--layer_index is required when --layer_strategy=index")
        index = layer_index - 1
        if index < 0 or index >= layer_scores.shape[0]:
            raise ValueError(f"Layer index {layer_index} is out of range 1..{layer_scores.shape[0]}")
        return layer_scores[index]
    raise ValueError(f"Unsupported layer strategy: {strategy}")


def strip_mps_incompatible_weight_norm(model, device):
    if device.type != "mps":
        return
    pos_conv = getattr(getattr(model, "encoder", None), "pos_conv", None)
    if isinstance(pos_conv, torch.nn.Sequential) and len(pos_conv) > 0:
        try:
            torch.nn.utils.remove_weight_norm(pos_conv[0], name="weight")
            print("Removed BEATs weight_norm for MPS compatibility.")
        except ValueError:
            pass


class FeatureManager:
    def __init__(self, args, device):
        self.args = args
        self.device = device
        self.beats_model = None
        self.ced_model = None
        self.ced_feature_extractor = None

    def cache_path(self, model_suffix, split_name, machine):
        path = Path(self.args.feature_cache_dir) / model_suffix / f"temp_{self.args.dataset_name}_{split_name}"
        path.mkdir(parents=True, exist_ok=True)
        return path / f"{split_name}_{self.args.pooling}_{machine}.pkl"

    def get_beats_model(self):
        if self.beats_model is None:
            from beats.BEATs import BEATs, BEATsConfig

            checkpoint = torch.load(self.args.beats_checkpoint, map_location="cpu")
            cfg = BEATsConfig(checkpoint["cfg"])
            model = BEATs(cfg)
            model.load_state_dict(checkpoint["model"])
            strip_mps_incompatible_weight_norm(model, self.device)
            model.to(self.device)
            model.eval()
            self.beats_model = model
        return self.beats_model

    def get_ced_model(self):
        if self.ced_model is None:
            from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

            self.ced_feature_extractor = AutoFeatureExtractor.from_pretrained(
                self.args.ced_model_dir,
                trust_remote_code=True,
                local_files_only=True,
            )
            model = AutoModelForAudioClassification.from_pretrained(
                self.args.ced_model_dir,
                trust_remote_code=True,
                local_files_only=True,
            )
            model.to(self.device)
            model.eval()
            self.ced_model = model
        return self.ced_model, self.ced_feature_extractor

    def pool_beats_features(self, features):
        bs = features.size(0)
        if self.args.pooling == "temporal":
            return features.reshape(bs, 62, 8, -1).mean(1)
        if self.args.pooling == "spectral":
            return features.reshape(bs, 62, 8, -1).mean(2)
        return features.mean(1)

    def pool_ced_features(self, features):
        bs = features.size(0)
        if self.args.pooling == "temporal":
            freq_bins = 4
            if features.size(1) % freq_bins != 0:
                return features.mean(1)
            return features.reshape(bs, freq_bins, -1, features.size(-1)).mean(2).flatten(1)
        if self.args.pooling == "spectral":
            freq_bins = 4
            if features.size(1) % freq_bins != 0:
                return features.mean(1)
            return features.reshape(bs, freq_bins, -1, features.size(-1)).mean(1).flatten(1)
        return features.mean(1)

    def extract_beats_layers(self, x):
        model = self.get_beats_model()
        x = x.to(self.device)
        padding_mask = torch.zeros(x.shape, device=self.device).bool()
        with torch.no_grad():
            _, _, attns = model.extract_features(x, padding_mask=padding_mask, need_weights=True, layer=11)
        layers = []
        for f_layer in attns[1:]:
            features = f_layer[0].transpose(0, 1)
            layers.append(self.pool_beats_features(features).cpu().unsqueeze(0))
        return torch.cat(layers, 0)

    def extract_ced_layers(self, x):
        model, feature_extractor = self.get_ced_model()
        captured_layers = []
        hooks = []

        def capture_layer(_, __, output):
            captured_layers.append(output.detach())

        for block in model.encoder.blocks:
            hooks.append(block.register_forward_hook(capture_layer))
        try:
            with torch.no_grad():
                inputs = feature_extractor(x.detach().cpu(), sampling_rate=16000, return_tensors="pt")
                inputs = {key: value.to(self.device) for key, value in inputs.items()}
                model(**inputs)
        finally:
            for hook in hooks:
                hook.remove()

        if not captured_layers:
            raise RuntimeError("CED feature extraction did not capture any transformer layer outputs.")
        return torch.cat(
            [self.pool_ced_features(layer_output).cpu().unsqueeze(0) for layer_output in captured_layers],
            dim=0,
        )

    def load_or_extract_base(self, model_family, mode, split_name, machine, file_list):
        if model_family == "beats":
            model_suffix = f"beats_ft1_{mode}"
        elif model_family == "ced":
            model_suffix = f"ced-tiny_{mode}"
        else:
            raise ValueError(f"Unsupported model family: {model_family}")

        feature_path = self.cache_path(model_suffix, split_name, machine)
        if feature_path.exists() and not self.args.overwrite_features:
            with open(feature_path, "rb") as handle:
                return pickle.load(handle)

        dataset = SubmissionAudioDataset(file_list, mode=mode, audio_length=self.args.audio_length)
        dataloader = DataLoader(dataset, batch_size=self.args.batch_size, pin_memory=False)
        layers = []
        for batch in tqdm(dataloader, f"| extract | {model_suffix} | {split_name} | {machine} |"):
            if model_family == "beats":
                layers.append(self.extract_beats_layers(batch["input"]))
            else:
                layers.append(self.extract_ced_layers(batch["input"]))
        clear_device_cache(self.device)
        features = torch.cat(layers, 1).flatten(2)
        with open(feature_path, "wb") as handle:
            pickle.dump(features, handle)
        return features

    def branch_features(self, branch, split_name, machine, file_list):
        if branch == "beats_ch1":
            return self.load_or_extract_base("beats", "ch1", split_name, machine, file_list)
        if branch == "beats_ch2":
            return self.load_or_extract_base("beats", "ch2", split_name, machine, file_list)
        if branch == "beats_mono":
            return self.load_or_extract_base("beats", "mono", split_name, machine, file_list)
        if branch == "beats_absdiff":
            ch1 = self.load_or_extract_base("beats", "ch1", split_name, machine, file_list)
            ch2 = self.load_or_extract_base("beats", "ch2", split_name, machine, file_list)
            return torch.abs(ch1 - ch2)
        if branch == "ced_tiny":
            return self.load_or_extract_base("ced", "mono", split_name, machine, file_list)
        if branch == "ced_tiny_ch1":
            return self.load_or_extract_base("ced", "ch1", split_name, machine, file_list)
        if branch == "ced_tiny_ch2":
            return self.load_or_extract_base("ced", "ch2", split_name, machine, file_list)
        if branch == "ced_tiny_absdiff":
            ch1 = self.load_or_extract_base("ced", "ch1", split_name, machine, file_list)
            ch2 = self.load_or_extract_base("ced", "ch2", split_name, machine, file_list)
            return torch.abs(ch1 - ch2)
        raise ValueError(f"Unsupported branch: {branch}")


def parse_weights(weight_specs, branches):
    weights = {branch: 1.0 for branch in branches}
    for spec in weight_specs:
        if "=" not in spec:
            raise ValueError(f"Weight spec must be name=value, got: {spec}")
        name, value = spec.split("=", 1)
        if name not in branches:
            raise ValueError(f"Weight specified for unknown branch {name}; branches={branches}")
        weights[name] = float(value)
    if sum(weights.values()) <= 0:
        raise ValueError("At least one branch weight must be positive.")
    return weights


def score_branch(args, train_layers, eval_layers, train_domains):
    source_indexes = torch.from_numpy(np.where(train_domains == "source")[0])
    target_indexes = torch.from_numpy(np.where(train_domains == "target")[0])
    if len(source_indexes) == 0 or len(target_indexes) == 0:
        raise ValueError("Both source and target normal training samples are required.")

    layer_scores = []
    for train_features, eval_features in zip(train_layers, eval_layers):
        scores = graph_density_score(
            train_features,
            eval_features,
            source_indexes,
            target_indexes,
            graph_k=args.graph_k,
            graph_alpha=args.graph_alpha,
            top_k=args.top_k,
            test_attach_k=args.test_attach_k,
            test_attach_alpha=args.test_attach_alpha,
            density_k=args.density_k,
            density_gamma=args.density_gamma,
        )
        layer_scores.append(scores)
    return aggregate_layer_scores(layer_scores, args.layer_strategy, args.layer_index)


def write_csv_no_header(path, rows):
    with open(path, "w", encoding="utf-8") as handle:
        for filename, value in rows:
            handle.write(f"{filename},{value}\n")


def yaml_scalar(value):
    if value is None or value == "" or value == "!!null":
        return "!!null"
    text = str(value)
    if text.startswith("!!"):
        return text
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def yaml_list_value(values):
    values = [str(value) for value in values if str(value)]
    return ", ".join(values) if values else "!!null"


def read_development_results(dev_result_csv):
    if not dev_result_csv:
        return []
    path = Path(dev_result_csv)
    if not path.exists():
        return []
    df = pd.read_csv(path)
    rows = []
    for _, row in df.sort_values("machine").iterrows():
        rows.append(
            {
                "machine": row["machine"],
                "auc_source": float(row["auc_source"]) * 100,
                "auc_target": float(row["auc_target"]) * 100,
                "pauc": float(row["pauc"]) * 100,
            }
        )
    return rows


def write_meta_files(args, output_dir):
    dev_results = read_development_results(args.dev_result_csv)
    meta_path = output_dir / f"{args.submission_label}.meta.yaml"
    lines = [
        "# Submission information",
        "submission:",
        f"  label: {yaml_scalar(args.submission_label)}",
        f"  name: {yaml_scalar(args.submission_name)}",
        f"  abbreviation: {yaml_scalar(args.submission_abbreviation)}",
        "  authors:",
        f"    - firstname: {yaml_scalar(args.author_firstname)}",
        f"      lastname: {yaml_scalar(args.author_lastname)}",
        f"      email: {yaml_scalar(args.author_email)}",
        "      corresponding: true",
        "      affiliation:",
        f"        institution: {yaml_scalar(args.author_institution)}",
        f"        department: {yaml_scalar(args.author_department)}",
        f"        location: {yaml_scalar(args.author_location)}",
        "",
        "# System information",
        "system:",
        "  description:",
        "    input_sampling_rate: 16kHz",
        "    data_augmentation: !!null",
        "    front_end: stereo channel splitting, mono averaging",
        "    acoustic_features: raw waveform, frozen audio embeddings",
        "    embeddings: BEATs-ft1, CED-tiny",
        "    machine_learning_method: kNN, graph smoothing, local density normalization, ensemble",
        "    aggregation_method: average",
        "    domain_adaptation_method: source-target memory bank, graph-based test alignment",
        "    domain_generalization_method: frozen pre-trained audio encoders",
        f"    ensemble_method_subsystem_count: {len(args.branches)}",
        "    decision_making: weighted average",
        "    attribute_usage: !!null",
        "    external_data_usage: pre-trained model embeddings",
        "    development_data_usage: development, hyper-parameter selection",
        "  complexity:",
        f"    total_parameters: {args.total_parameters}",
        "  external_datasets:",
        "    - name: AudioSet / AS-2M pre-training data for BEATs and CED-tiny",
        "      url: !!null",
        f"  source_code: {yaml_scalar(args.source_code)}",
        "",
        "# System configuration",
        "configuration:",
        f"  branches: {yaml_scalar(yaml_list_value(args.branches))}",
        f"  branch_weights: {yaml_scalar(yaml_list_value(args.weights))}",
        f"  graph_k: {args.graph_k}",
        f"  graph_alpha: {args.graph_alpha}",
        f"  test_attach_k: {args.test_attach_k}",
        f"  test_attach_alpha: {args.test_attach_alpha}",
        f"  density_k: {args.density_k}",
        f"  density_gamma: {args.density_gamma}",
        f"  layer_strategy: {yaml_scalar(args.layer_strategy)}",
        f"  branch_score_normalization: {yaml_scalar(args.branch_score_norm)}",
        f"  decision_policy: {yaml_scalar(f'top {args.decision_top_percent:.4f} fraction per machine/section')}",
        "",
        "# System results",
        "results:",
        "  development_dataset:",
    ]
    if dev_results:
        for row in dev_results:
            lines.extend(
                [
                    f"    {row['machine']}:",
                    f"      auc_source: {row['auc_source']:.6f}",
                    f"      auc_target: {row['auc_target']:.6f}",
                    f"      pauc: {row['pauc']:.6f}",
                ]
            )
    else:
        lines.append("    !!null")
    meta_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # A short human-readable companion file is useful locally; the YAML above is the official metadata file.
    (output_dir / "meta_information.txt").write_text(
        f"Official metadata file: {meta_path.name}\n"
        f"Branches: {', '.join(args.branches)}\n"
        f"Weights: {', '.join(args.weights)}\n",
        encoding="utf-8",
    )


def zip_submission(output_dir, zip_name):
    zip_path = output_dir / zip_name
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(output_dir.iterdir()):
            if path == zip_path or path.is_dir():
                continue
            archive.write(path, arcname=path.name)
    return zip_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--additional_dir", default="datasets/dcase2026_task2/additional_training_unzipped")
    parser.add_argument("--evaluation_dir", default="datasets/dcase2026_task2/evaluation_unzipped")
    parser.add_argument("--dataset_name", default="dcase2026_submission")
    parser.add_argument("--pooling", default="temporal", choices=["temporal", "spectral", "mean"])
    parser.add_argument("--feature_cache_dir", default="submission_features")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--beats_checkpoint", default="BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt1.pt")
    parser.add_argument("--ced_model_dir", default="pretrained/ced-tiny")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--audio_length", type=int, default=160000)
    parser.add_argument("--overwrite_features", action="store_true", default=False)
    parser.add_argument(
        "--branches",
        nargs="+",
        default=["beats_ch1", "beats_absdiff", "ced_tiny_absdiff", "ced_tiny"],
    )
    parser.add_argument(
        "--weights",
        nargs="*",
        default=["beats_ch1=1.0", "beats_absdiff=1.75", "ced_tiny_absdiff=1.25", "ced_tiny=0.5"],
    )
    parser.add_argument("--layer_strategy", default="mean", choices=["mean", "last", "index"])
    parser.add_argument("--layer_index", type=int, default=None)
    parser.add_argument("--branch_score_norm", default="eval_zscore", choices=["none", "eval_zscore"])
    parser.add_argument("--top_k", type=int, default=1)
    parser.add_argument("--graph_k", type=int, default=5)
    parser.add_argument("--graph_alpha", type=float, default=0.2)
    parser.add_argument("--test_attach_k", type=int, default=1)
    parser.add_argument("--test_attach_alpha", type=float, default=0.3)
    parser.add_argument("--density_k", type=int, default=3)
    parser.add_argument("--density_gamma", type=float, default=0.5)
    parser.add_argument("--decision_top_percent", type=float, default=0.1)
    parser.add_argument("--zip_name", default="dcase2026_submission.zip")
    parser.add_argument("--machines", nargs="*", default=None)
    parser.add_argument("--dry_run", action="store_true", default=False)
    parser.add_argument("--submission_label", default="Infolence_Inst_task2_1")
    parser.add_argument("--submission_name", default="Dual-channel graph-density frozen encoder ensemble")
    parser.add_argument("--submission_abbreviation", default="DCGraph")
    parser.add_argument("--author_firstname", default="Firstname")
    parser.add_argument("--author_lastname", default="Lastname")
    parser.add_argument("--author_email", default="email@example.com")
    parser.add_argument("--author_institution", default="Institution")
    parser.add_argument("--author_department", default="!!null")
    parser.add_argument("--author_location", default="!!null")
    parser.add_argument("--source_code", default="!!null")
    parser.add_argument("--total_parameters", type=int, default=96300000)
    parser.add_argument(
        "--dev_result_csv",
        default=(
            "out/dcase2026_test/score_ensemble/"
            "branchesbeats_ch1-beats_absdiff-ced_tiny_absdiff-ced_tiny_topk1/"
            "graphmodeseparate_jointk5_alpha0.2_directedFalse_weightingbinary_tau0.1_"
            "kss5_ttfull_ktt5_kts10_wts0.1_testa_md529d9c710/"
            "weightsbeats_ch1=1.0-beats_absdiff=1.75-ced_tiny_absdiff=1.25-ced_tiny=0.5/"
            "log_20260608-192802/result_ensemble_branch_best_weighted.csv"
        ),
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir or f"submission_dcase2026_{time.strftime('%Y%m%d-%H%M%S')}")
    output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    print(f"device used: {device}")

    data = load_submission_data(args.additional_dir, args.evaluation_dir, args.machines)
    print("dataset summary:")
    for machine, machine_data in data.items():
        num_source = int((machine_data["train_domains"] == "source").sum())
        num_target = int((machine_data["train_domains"] == "target").sum())
        print(
            f"  {machine}: train={len(machine_data['train_files'])} "
            f"(source={num_source}, target={num_target}), "
            f"evaluation={len(machine_data['eval_files'])}, sections={machine_data['sections']}"
        )
    if args.dry_run:
        print("dry run completed; no features or submission files were generated.")
        return
    weights = parse_weights(args.weights, args.branches)
    manager = FeatureManager(args, device)

    all_score_records = []
    for machine, machine_data in data.items():
        print(f"machine: {machine}")
        branch_scores = []
        branch_weights = []
        for branch in args.branches:
            print(f"  branch: {branch}")
            train_layers = manager.branch_features(branch, "additional", machine, machine_data["train_files"])
            eval_layers = manager.branch_features(branch, "evaluation", machine, machine_data["eval_files"])
            scores = score_branch(args, train_layers, eval_layers, machine_data["train_domains"])
            if args.branch_score_norm == "eval_zscore":
                scores = zscore(scores)
            branch_scores.append(scores)
            branch_weights.append(weights[branch])

        final_scores = np.average(np.stack(branch_scores, axis=0), axis=0, weights=np.asarray(branch_weights))
        filenames = [path.name for path in machine_data["eval_files"]]
        sections = [section_id_from_name(path) for path in machine_data["eval_files"]]
        machine_df = pd.DataFrame({"filename": filenames, "section": sections, "score": final_scores})

        for section, section_df in machine_df.groupby("section"):
            section_df = section_df.sort_values("filename")
            score_name = f"anomaly_score_{machine}_section_{section}.csv"
            decision_name = f"decision_result_{machine}_section_{section}.csv"
            score_path = output_dir / score_name
            decision_path = output_dir / decision_name

            threshold = section_df["score"].quantile(1.0 - args.decision_top_percent)
            decisions = (section_df["score"] >= threshold).astype(int)
            write_csv_no_header(score_path, zip(section_df["filename"], [f"{score:.10f}" for score in section_df["score"]]))
            write_csv_no_header(decision_path, zip(section_df["filename"], decisions.tolist()))
            all_score_records.append(
                {
                    "machine": machine,
                    "section": section,
                    "num_files": len(section_df),
                    "decision_threshold": threshold,
                    "num_anomaly_decisions": int(decisions.sum()),
                    "score_file": score_name,
                    "decision_file": decision_name,
                }
            )

    pd.DataFrame(all_score_records).to_csv(output_dir / "submission_manifest.csv", index=False)
    write_meta_files(args, output_dir)
    zip_path = zip_submission(output_dir, args.zip_name)
    print(f"submission directory: {output_dir}")
    print(f"submission zip: {zip_path}")


if __name__ == "__main__":
    main()
