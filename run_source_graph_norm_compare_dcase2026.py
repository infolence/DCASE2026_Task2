import argparse
import os
import pickle
import time

import numpy as np
import pandas as pd
import torch
import torchaudio
from scipy.stats import hmean
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

from src.datasets.audio_dataset import AudioDataset
from src.datasets.prepare_dcase2026 import get_dcase2026


def calc_dist_matrix(x, y):
    x = torch.flatten(x, 1).float()
    y = torch.flatten(y, 1).float()
    x_norm = (x**2).sum(dim=1, keepdim=True)
    y_norm = (y**2).sum(dim=1, keepdim=True).T
    return torch.sqrt(torch.clamp(x_norm + y_norm - 2 * x @ y.T, min=0.0))


def calc_scaled_dist_matrix(x, y):
    dist = calc_dist_matrix(x, y)
    return dist / (dist.mean() + torch.finfo(dist.dtype).eps)


def build_source_graph_memory(H_s, k_graph=5, alpha=0.2):
    H_s_flat = torch.flatten(H_s, 1)
    num_nodes = H_s_flat.size(0)
    if num_nodes <= 1 or k_graph <= 0:
        return H_s_flat

    k_graph = min(k_graph, num_nodes - 1)
    graph_features = torch.nn.functional.normalize(H_s_flat, p=2, dim=1)
    similarity = graph_features @ graph_features.T
    similarity.fill_diagonal_(-torch.inf)
    knn_indexes = torch.topk(similarity, k=k_graph, dim=1, largest=True).indices

    adjacency = torch.zeros(num_nodes, num_nodes, dtype=H_s_flat.dtype, device=H_s_flat.device)
    adjacency.scatter_(1, knn_indexes, 1.0)
    adjacency = ((adjacency + adjacency.T) > 0).to(dtype=H_s_flat.dtype)
    adjacency = adjacency + torch.eye(num_nodes, dtype=H_s_flat.dtype, device=H_s_flat.device)

    degree = adjacency.sum(dim=1).clamp_min(torch.finfo(H_s_flat.dtype).eps)
    degree_inv_sqrt = degree.pow(-0.5)
    A_norm = degree_inv_sqrt[:, None] * adjacency * degree_inv_sqrt[None, :]
    return (1 - alpha) * H_s_flat + alpha * (A_norm @ H_s_flat)


def build_graph_memory_from_distance(H, graph_dist, k_graph=5, alpha=0.2):
    H_flat = torch.flatten(H, 1)
    num_nodes = H_flat.size(0)
    if num_nodes <= 1 or k_graph <= 0:
        return H_flat

    k_graph = min(k_graph, num_nodes - 1)
    graph_dist = graph_dist.clone()
    graph_dist.fill_diagonal_(torch.inf)
    knn_indexes = torch.topk(graph_dist, k=k_graph, dim=1, largest=False).indices

    adjacency = torch.zeros(num_nodes, num_nodes, dtype=H_flat.dtype, device=H_flat.device)
    adjacency.scatter_(1, knn_indexes, 1.0)
    adjacency = ((adjacency + adjacency.T) > 0).to(dtype=H_flat.dtype)
    adjacency = adjacency + torch.eye(num_nodes, dtype=H_flat.dtype, device=H_flat.device)

    degree = adjacency.sum(dim=1).clamp_min(torch.finfo(H_flat.dtype).eps)
    degree_inv_sqrt = degree.pow(-0.5)
    A_norm = degree_inv_sqrt[:, None] * adjacency * degree_inv_sqrt[None, :]
    return (1 - alpha) * H_flat + alpha * (A_norm @ H_flat)


def build_graph_memory_from_topology_features(topology_features, node_features, k_graph=5, alpha=0.2):
    topology_features = torch.flatten(topology_features, 1)
    node_features = torch.flatten(node_features, 1)
    num_nodes = node_features.size(0)
    if num_nodes <= 1 or k_graph <= 0:
        return node_features

    k_graph = min(k_graph, num_nodes - 1)
    graph_features = torch.nn.functional.normalize(topology_features, p=2, dim=1)
    similarity = graph_features @ graph_features.T
    similarity.fill_diagonal_(-torch.inf)
    knn_indexes = torch.topk(similarity, k=k_graph, dim=1, largest=True).indices

    adjacency = torch.zeros(num_nodes, num_nodes, dtype=node_features.dtype, device=node_features.device)
    adjacency.scatter_(1, knn_indexes, 1.0)
    adjacency = ((adjacency + adjacency.T) > 0).to(dtype=node_features.dtype)
    adjacency = adjacency + torch.eye(num_nodes, dtype=node_features.dtype, device=node_features.device)

    degree = adjacency.sum(dim=1).clamp_min(torch.finfo(node_features.dtype).eps)
    degree_inv_sqrt = degree.pow(-0.5)
    A_norm = degree_inv_sqrt[:, None] * adjacency * degree_inv_sqrt[None, :]
    return (1 - alpha) * node_features + alpha * (A_norm @ node_features)


def build_fully_connected_graph_memory(H, alpha=0.2):
    H_flat = torch.flatten(H, 1)
    num_nodes = H_flat.size(0)
    if num_nodes <= 1:
        return H_flat

    adjacency = torch.ones(num_nodes, num_nodes, dtype=H_flat.dtype, device=H_flat.device)
    degree = adjacency.sum(dim=1).clamp_min(torch.finfo(H_flat.dtype).eps)
    degree_inv_sqrt = degree.pow(-0.5)
    A_norm = degree_inv_sqrt[:, None] * adjacency * degree_inv_sqrt[None, :]
    return (1 - alpha) * H_flat + alpha * (A_norm @ H_flat)


def build_joint_graph_memory(H_s, H_t, k_graph=5, alpha=0.2):
    H_s_flat = torch.flatten(H_s, 1)
    H_t_flat = torch.flatten(H_t, 1)
    source_size = H_s_flat.size(0)
    H_all = torch.cat([H_s_flat, H_t_flat], dim=0)
    H_all_graph = build_source_graph_memory(H_all, k_graph=k_graph, alpha=alpha)
    return H_all_graph[:source_size], H_all_graph[source_size:]


def build_joint_graph_memory_with_acoustic(H_s, H_t, acoustic_s, acoustic_t, k_graph=5, alpha=0.2, acoustic_lambda=0.2):
    H_s_flat = torch.flatten(H_s, 1)
    H_t_flat = torch.flatten(H_t, 1)
    source_size = H_s_flat.size(0)
    H_all = torch.cat([H_s_flat, H_t_flat], dim=0)
    acoustic_all = torch.cat([acoustic_s, acoustic_t], dim=0)
    beats_dist = calc_scaled_dist_matrix(H_all, H_all)
    acoustic_dist = calc_scaled_dist_matrix(acoustic_all, acoustic_all)
    graph_dist = beats_dist + acoustic_lambda * acoustic_dist
    H_all_graph = build_graph_memory_from_distance(H_all, graph_dist, k_graph=k_graph, alpha=alpha)
    return H_all_graph[:source_size], H_all_graph[source_size:]


def build_joint_graph_memory_with_acoustic_node_features(H_s, H_t, acoustic_s, acoustic_t, gamma, k_graph=5, alpha=0.2):
    H_s_flat = torch.flatten(H_s, 1)
    H_t_flat = torch.flatten(H_t, 1)
    source_size = H_s_flat.size(0)
    topology_features = torch.cat([H_s_flat, H_t_flat], dim=0)
    node_features = torch.cat([
        torch.cat([H_s_flat, gamma * acoustic_s], dim=1),
        torch.cat([H_t_flat, gamma * acoustic_t], dim=1),
    ], dim=0)
    H_all_graph = build_graph_memory_from_topology_features(
        topology_features,
        node_features,
        k_graph=k_graph,
        alpha=alpha,
    )
    return H_all_graph[:source_size], H_all_graph[source_size:]


def extract_acoustic_feature(filename, audio_length=160000):
    wave, sr = torchaudio.load(filename)
    if sr != 16000:
        raise ValueError(f"Sample rate is not 16kHz: {sr}")
    if wave.size(0) < 2:
        wave = wave.repeat(2, 1)
    wave = wave[:2]
    if wave.size(1) < audio_length:
        wave = torch.nn.functional.pad(wave, (0, audio_length - wave.size(1)))
    else:
        wave = wave[:, :audio_length]

    eps = torch.finfo(wave.dtype).eps
    ch1, ch2 = wave[0], wave[1]
    g1 = torch.log((ch1.pow(2).mean() + eps) / (ch2.pow(2).mean() + eps))

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr,
        n_fft=1024,
        hop_length=512,
        n_mels=64,
        power=2.0,
    )
    mel1 = torch.log(mel_transform(ch1) + eps)
    mel2 = torch.log(mel_transform(ch2) + eps)
    g2 = torch.mean(torch.abs(mel1 - mel2))

    ch1_centered = ch1 - ch1.mean()
    ch2_centered = ch2 - ch2.mean()
    g3 = torch.sum(ch1_centered * ch2_centered) / (
        torch.sqrt(torch.sum(ch1_centered.pow(2)) * torch.sum(ch2_centered.pow(2))) + eps
    )
    return torch.stack([g1, g2, g3]).float()


def extract_acoustic_features(file_list, audio_length=160000):
    features = [extract_acoustic_feature(filename, audio_length=audio_length) for filename in file_list]
    return torch.stack(features, dim=0)


def standardize_train_test_features(train_features, test_features):
    mean = train_features.mean(dim=0, keepdim=True)
    std = train_features.std(dim=0, keepdim=True).clamp_min(torch.finfo(train_features.dtype).eps)
    return (train_features - mean) / std, (test_features - mean) / std


def eval_score(gt_list, scores):
    gt_list = np.asarray(gt_list)
    roc_curve(gt_list, scores)
    img_roc_auc = roc_auc_score(gt_list, scores)
    pauc = roc_auc_score(gt_list, scores, max_fpr=0.1)
    precision, recall, _ = precision_recall_curve(gt_list, scores)
    f1_scores = (2 * precision * recall) / (precision + recall + np.finfo(float).eps)
    return img_roc_auc, pauc, f1_scores[np.argmax(f1_scores)]


def load_feature_layers(model_name, dataset_name, split_name, pooling_feature, machine_name, save_path):
    feature_path = os.path.join(
        f"{save_path}_{model_name}",
        f"temp_{dataset_name}_{split_name}",
        f"{split_name}_{pooling_feature}_{machine_name}.pkl",
    )
    if not os.path.exists(feature_path):
        raise FileNotFoundError(f"Missing cached feature file: {feature_path}")
    with open(feature_path, "rb") as handle:
        return pickle.load(handle)


def domain_wise_zscore(scores, source_list_machine):
    scores = scores.copy()
    for mask in (source_list_machine, ~source_list_machine):
        scores[mask] = (scores[mask] - scores[mask].mean()) / (scores[mask].std() + np.finfo(float).eps)
    return scores


def memory_local_density(memory_bank, topk_indices, density_k):
    num_memory = memory_bank.size(0)
    if num_memory <= 1:
        return torch.ones(topk_indices.size(0), dtype=memory_bank.dtype)

    k = min(density_k + 1, num_memory)
    memory_dist = calc_dist_matrix(memory_bank, memory_bank)
    density_values, _ = torch.topk(memory_dist, k=k, dim=1, largest=False)
    density = density_values[:, 1:].mean(dim=1) if k > 1 else torch.ones(num_memory, dtype=memory_bank.dtype)
    return density[topk_indices[:, 0].cpu()]


def compute_scores(source_dist, target_dist, source_memory_bank, target_memory_bank, top_k, density_k):
    topk_value_source, topk_index_source = torch.topk(source_dist, k=top_k, dim=1, largest=False)
    topk_value_target, topk_index_target = torch.topk(target_dist, k=top_k, dim=1, largest=False)

    value_source = torch.mean(topk_value_source, 1).cpu().numpy()
    value_target = torch.mean(topk_value_target, 1).cpu().numpy()
    scores_wo_norm = np.minimum(value_source, value_target)

    source_density = memory_local_density(source_memory_bank, topk_index_source, density_k).numpy()
    target_density = memory_local_density(target_memory_bank, topk_index_target, density_k).numpy()
    value_source_ldn = value_source / (source_density + np.finfo(float).eps)
    value_target_ldn = value_target / (target_density + np.finfo(float).eps)
    scores_local_density = np.minimum(value_source_ldn, value_target_ldn)

    return scores_wo_norm, scores_local_density, source_density, target_density


def compute_knn_min_score(source_dist, target_dist, top_k):
    topk_value_source, _ = torch.topk(source_dist, k=top_k, dim=1, largest=False)
    topk_value_target, _ = torch.topk(target_dist, k=top_k, dim=1, largest=False)
    value_source = torch.mean(topk_value_source, 1).cpu().numpy()
    value_target = torch.mean(topk_value_target, 1).cpu().numpy()
    return np.minimum(value_source, value_target)


def domain_wise_local_density(scores_wo_norm, source_density, target_density, source_list_machine):
    scores = scores_wo_norm.copy()
    domain_density = np.where(source_list_machine, source_density, target_density)
    return scores / (domain_density + np.finfo(float).eps)


def compute_global_official_score(df):
    return hmean(df[["auc_source", "auc_target", "pauc"]].to_numpy().reshape(-1))


def summarize(df_log, save_dir, suffix):
    df_log.to_csv(f"{save_dir}/result_{suffix}.csv", index=False)
    metric_columns = [column for column in df_log.columns if column not in ("layer", "machine")]
    df_avg = df_log.groupby("layer")[metric_columns].agg(hmean)
    df_avg["official_score"] = df_log.groupby("layer").apply(compute_global_official_score)
    df_avg["oc"] = df_avg["official_score"]
    best_each_machine = df_log.loc[df_log.groupby("machine")["official_score"].idxmax()]
    final_best_score = pd.DataFrame([{
        "auc_source": hmean(best_each_machine["auc_source"]),
        "auc_target": hmean(best_each_machine["auc_target"]),
        "pauc": hmean(best_each_machine["pauc"]),
        "official_score": compute_global_official_score(best_each_machine),
    }])
    df_avg.to_csv(f"{save_dir}/df_avg_{suffix}.csv", index=False)
    best_each_machine.to_csv(f"{save_dir}/best_each_machine_{suffix}.csv", index=False)
    final_best_score.to_csv(f"{save_dir}/final_best_score_{suffix}.csv", index=False)
    return final_best_score.iloc[0].to_dict()


def evaluate_variant(gt_list, source_list_machine, scores):
    gt_source = gt_list[(source_list_machine == True) | (gt_list != 0)]
    gt_target = gt_list[(source_list_machine == False) | (gt_list != 0)]
    score_source = scores[(source_list_machine == True) | (gt_list != 0)]
    score_target = scores[(source_list_machine == False) | (gt_list != 0)]
    auc_all, pauc_all, f1_all = eval_score(gt_list, scores)
    auc_source, pauc_source, f1_source = eval_score(gt_source, score_source)
    auc_target, pauc_target, f1_target = eval_score(gt_target, score_target)
    return {
        "auc_source": auc_source,
        "auc_target": auc_target,
        "pauc": pauc_all,
        "official_score": hmean([auc_source, auc_target, pauc_all]),
        "auc": auc_all,
        "pauc_source": pauc_source,
        "pauc_target": pauc_target,
        "f1": f1_all,
        "f1_source": f1_source,
        "f1_target": f1_target,
    }


parser = argparse.ArgumentParser()
parser.add_argument("--model_name", type=str, default="beats_ft1")
parser.add_argument("--dataset_name", type=str, default="dcase2026")
parser.add_argument("--train_split", type=str, default="train")
parser.add_argument("--eval_split", type=str, default="test")
parser.add_argument("--pooling", type=str, default="temporal")
parser.add_argument("--save_path", type=str, default="train_features")
parser.add_argument("--top_k", type=int, default=1)
parser.add_argument("--use_source_graph", action="store_true", default=False)
parser.add_argument("--use_target_graph", action="store_true", default=False)
parser.add_argument("--use_joint_graph", action="store_true", default=False)
parser.add_argument("--use_acoustic_graph", action="store_true", default=False)
parser.add_argument("--use_acoustic_score", action="store_true", default=False)
parser.add_argument("--use_acoustic_node_features", action="store_true", default=False)
parser.add_argument("--acoustic_lambda", type=float, default=0.2)
parser.add_argument("--score_betas", nargs="*", type=float, default=[0.05, 0.1, 0.2])
parser.add_argument("--node_feature_gammas", nargs="*", type=float, default=[1.0, 2.0, 5.0, 10.0])
parser.add_argument("--graph_k", type=int, default=5)
parser.add_argument("--graph_alpha", type=float, default=0.2)
parser.add_argument("--target_graph_alpha", type=float, default=None)
parser.add_argument("--density_k", type=int, default=5)
parser.add_argument("--machines", nargs="*", default=None)
args = parser.parse_args()

datasets = get_dcase2026(args.train_split)
train_data = datasets["train"]
test_data = datasets[args.eval_split]
machine_names = np.unique(train_data["machine_names"])
if args.machines is not None:
    machine_names = np.array([machine for machine in machine_names if machine in args.machines])

save_dir = (
    f"out/{args.dataset_name}_test/source_graph_norm_compare/"
    f"model{args.model_name}_topk{args.top_k}_pooling{args.pooling}_"
    f"sourcegraph{args.use_source_graph}_k{args.graph_k}_alpha{args.graph_alpha}_"
    f"targetgraph{args.use_target_graph}_k{args.graph_k}_alpha{args.graph_alpha if args.target_graph_alpha is None else args.target_graph_alpha}_"
    f"jointgraph{args.use_joint_graph}_k{args.graph_k}_alpha{args.graph_alpha}_"
    f"acousticgraph{args.use_acoustic_graph}_lambda{args.acoustic_lambda}_"
    f"acousticscore{args.use_acoustic_score}_betas{'-'.join(map(str, args.score_betas))}_"
    f"acousticnode{args.use_acoustic_node_features}_gammas{'-'.join(map(str, args.node_feature_gammas))}_"
    f"densityk{args.density_k}/"
    f"log_{time.strftime('%Y%m%d-%H%M%S')}"
)
os.makedirs(save_dir, exist_ok=True)

logs = {"wo_norm": [], "domain_zscore": [], "local_density": [], "domain_local_density": []}
if args.use_acoustic_score:
    for beta in args.score_betas:
        logs[f"acoustic_score_beta{beta}"] = []
        logs[f"acoustic_score_beta{beta}_domain_zscore"] = []
if args.use_acoustic_node_features:
    for gamma in args.node_feature_gammas:
        logs[f"acoustic_node_gamma{gamma}_domain_zscore"] = []
for class_name in machine_names:
    print(f"class name: {class_name}")
    train_dataset = AudioDataset(
        file_list=train_data["file_list"],
        label_list=train_data["label_list"],
        machine_list=train_data["machine_names"],
        source_list=train_data["source_list"],
        machine_name=class_name,
    )
    test_dataset = AudioDataset(
        file_list=test_data["file_list"],
        label_list=test_data["label_list"],
        machine_list=test_data["machine_names"],
        source_list=test_data["source_list"],
        machine_name=class_name,
    )
    train_source_mask = np.array(train_dataset.source_list) == "source"
    train_source_indexes = torch.from_numpy(np.where(train_source_mask)[0])
    train_target_indexes = torch.from_numpy(np.where(~train_source_mask)[0])
    train_acoustic = test_acoustic = None
    if args.use_acoustic_graph or args.use_acoustic_score or args.use_acoustic_node_features:
        print(f"extract acoustic features for {class_name}")
        train_acoustic = extract_acoustic_features(train_dataset.file_list)
        test_acoustic = extract_acoustic_features(test_dataset.file_list)
        train_acoustic, test_acoustic = standardize_train_test_features(train_acoustic, test_acoustic)

    train_layers = load_feature_layers(
        args.model_name, args.dataset_name, args.train_split, args.pooling, class_name, args.save_path
    )
    test_layers = load_feature_layers(
        args.model_name, args.dataset_name, args.eval_split, args.pooling, class_name, args.save_path
    )

    machine_list = np.array(test_data["machine_names"])
    source_list = np.array(test_data["source_list"])
    source_list_machine = source_list[machine_list == class_name].reshape(-1) == "source"
    gt_list = np.asarray(test_dataset.label_list).reshape(-1)

    for layer_index, (train_features, test_features) in enumerate(zip(train_layers, test_layers), start=1):
        source_memory_bank = torch.flatten(train_features[train_source_indexes], 1)
        target_memory_bank = torch.flatten(train_features[train_target_indexes], 1)
        if args.use_joint_graph:
            if args.use_acoustic_graph:
                source_memory_bank, target_memory_bank = build_joint_graph_memory_with_acoustic(
                    source_memory_bank,
                    target_memory_bank,
                    train_acoustic[train_source_indexes],
                    train_acoustic[train_target_indexes],
                    k_graph=args.graph_k,
                    alpha=args.graph_alpha,
                    acoustic_lambda=args.acoustic_lambda,
                )
            else:
                source_memory_bank, target_memory_bank = build_joint_graph_memory(
                    source_memory_bank,
                    target_memory_bank,
                    k_graph=args.graph_k,
                    alpha=args.graph_alpha,
                )
        elif args.use_source_graph:
            source_memory_bank = build_source_graph_memory(
                source_memory_bank,
                k_graph=args.graph_k,
                alpha=args.graph_alpha,
            )
        if not args.use_joint_graph and args.use_target_graph:
            target_alpha = args.graph_alpha if args.target_graph_alpha is None else args.target_graph_alpha
            target_memory_bank = build_source_graph_memory(
                target_memory_bank,
                k_graph=args.graph_k,
                alpha=target_alpha,
            )
        test_features = torch.flatten(test_features, 1)

        source_dist = calc_dist_matrix(test_features, source_memory_bank)
        target_dist = calc_dist_matrix(test_features, target_memory_bank)
        scores_wo_norm, scores_local_density, source_density, target_density = compute_scores(
            source_dist,
            target_dist,
            source_memory_bank,
            target_memory_bank,
            args.top_k,
            args.density_k,
        )
        scores_domain_zscore = domain_wise_zscore(scores_wo_norm, source_list_machine)
        scores_domain_local_density = domain_wise_local_density(
            scores_wo_norm,
            source_density,
            target_density,
            source_list_machine,
        )
        acoustic_scores = None
        if args.use_acoustic_score:
            acoustic_source_dist = calc_scaled_dist_matrix(test_acoustic, train_acoustic[train_source_indexes])
            acoustic_target_dist = calc_scaled_dist_matrix(test_acoustic, train_acoustic[train_target_indexes])
            acoustic_scores = compute_knn_min_score(
                acoustic_source_dist,
                acoustic_target_dist,
                args.top_k,
            )

        for suffix, scores in (
            ("wo_norm", scores_wo_norm),
            ("domain_zscore", scores_domain_zscore),
            ("local_density", scores_local_density),
            ("domain_local_density", scores_domain_local_density),
        ):
            row = evaluate_variant(gt_list, source_list_machine, scores)
            row.update({"layer": layer_index, "machine": class_name})
            logs[suffix].append(row)
        if args.use_acoustic_score:
            for beta in args.score_betas:
                fused_scores = scores_wo_norm + beta * acoustic_scores
                for suffix, scores in (
                    (f"acoustic_score_beta{beta}", fused_scores),
                    (f"acoustic_score_beta{beta}_domain_zscore", domain_wise_zscore(fused_scores, source_list_machine)),
                ):
                    row = evaluate_variant(gt_list, source_list_machine, scores)
                    row.update({"layer": layer_index, "machine": class_name})
                    logs[suffix].append(row)

        if args.use_acoustic_node_features:
            for gamma in args.node_feature_gammas:
                source_node_bank, target_node_bank = build_joint_graph_memory_with_acoustic_node_features(
                    torch.flatten(train_features[train_source_indexes], 1),
                    torch.flatten(train_features[train_target_indexes], 1),
                    train_acoustic[train_source_indexes],
                    train_acoustic[train_target_indexes],
                    gamma=gamma,
                    k_graph=args.graph_k,
                    alpha=args.graph_alpha,
                )
                test_node_features = torch.cat([test_features, gamma * test_acoustic], dim=1)
                source_node_dist = calc_dist_matrix(test_node_features, source_node_bank)
                target_node_dist = calc_dist_matrix(test_node_features, target_node_bank)
                acoustic_node_scores = compute_knn_min_score(
                    source_node_dist,
                    target_node_dist,
                    args.top_k,
                )
                suffix = f"acoustic_node_gamma{gamma}_domain_zscore"
                row = evaluate_variant(
                    gt_list,
                    source_list_machine,
                    domain_wise_zscore(acoustic_node_scores, source_list_machine),
                )
                row.update({"layer": layer_index, "machine": class_name})
                logs[suffix].append(row)

summary_rows = []
for suffix, rows in logs.items():
    final = summarize(pd.DataFrame(rows), save_dir, suffix)
    final["scoring"] = suffix
    summary_rows.append(final)

summary = pd.DataFrame(summary_rows)[["scoring", "auc_source", "auc_target", "pauc", "official_score"]]
summary.to_csv(f"{save_dir}/summary.csv", index=False)
print(summary)
print(f"Save log to {save_dir}")
