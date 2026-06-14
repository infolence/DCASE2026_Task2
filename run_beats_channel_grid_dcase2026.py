import argparse
import itertools
import os
import pickle
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import hmean
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

from src.datasets.prepare_dcase2026 import get_dcase2026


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


def best_graph_density_score(
    train_features,
    test_features,
    train_source_indexes,
    train_target_indexes,
    graph_k=5,
    graph_alpha=0.2,
    top_k=1,
    test_attach_k=1,
    test_attach_alpha=0.3,
    density_k=3,
    density_gamma=0.5,
):
    source_memory = build_single_graph_memory(train_features[train_source_indexes], graph_k, graph_alpha)
    target_memory = build_single_graph_memory(train_features[train_target_indexes], graph_k, graph_alpha)
    test_features = attach_test_to_refined_memory(
        test_features,
        source_memory,
        target_memory,
        k_attach=test_attach_k,
        alpha=test_attach_alpha,
    )

    joint_memory = torch.cat([source_memory, target_memory], dim=0)
    joint_density = compute_memory_density(joint_memory, k_density=density_k)
    source_density = joint_density[: source_memory.size(0)]
    target_density = joint_density[source_memory.size(0):]

    source_score = memory_knn_score(test_features, source_memory, source_density, top_k, density_gamma)
    target_score = memory_knn_score(test_features, target_memory, target_density, top_k, density_gamma)
    return np.minimum(source_score.cpu().numpy(), target_score.cpu().numpy())


def domain_wise_zscore(scores, source_list_machine):
    scores = scores.copy()
    for mask in (source_list_machine, ~source_list_machine):
        scores[mask] = (scores[mask] - scores[mask].mean()) / (scores[mask].std() + np.finfo(float).eps)
    return scores


def evaluate_variant(gt_list, source_list_machine, scores):
    gt_list = np.asarray(gt_list)
    source_mask = (source_list_machine == True) | (gt_list != 0)
    target_mask = (source_list_machine == False) | (gt_list != 0)
    roc_curve(gt_list, scores)
    auc = roc_auc_score(gt_list, scores)
    pauc = roc_auc_score(gt_list, scores, max_fpr=0.1)
    auc_source = roc_auc_score(gt_list[source_mask], scores[source_mask])
    auc_target = roc_auc_score(gt_list[target_mask], scores[target_mask])
    precision, recall, _ = precision_recall_curve(gt_list, scores)
    f1_scores = (2 * precision * recall) / (precision + recall + np.finfo(float).eps)
    official_score = hmean([auc_source, auc_target, pauc])
    return {
        "auc": auc,
        "pauc": pauc,
        "auc_source": auc_source,
        "auc_target": auc_target,
        "official_score": official_score,
        "f1": f1_scores[np.argmax(f1_scores)],
    }


def compute_global_official_score(df):
    return hmean(df[["auc_source", "auc_target", "pauc"]].to_numpy().reshape(-1))


def summarize_metric_rows(rows):
    df = pd.DataFrame(rows)
    return {
        "auc_source": hmean(df["auc_source"]),
        "auc_target": hmean(df["auc_target"]),
        "pauc": hmean(df["pauc"]),
        "official_score": compute_global_official_score(df),
    }


def load_feature_layers(save_path, model_name, dataset_name, split_name, pooling, machine):
    feature_path = os.path.join(
        f"{save_path}_{model_name}",
        f"temp_{dataset_name}_{split_name}",
        f"{split_name}_{pooling}_{machine}.pkl",
    )
    if not os.path.exists(feature_path):
        raise FileNotFoundError(feature_path)
    with open(feature_path, "rb") as handle:
        return pickle.load(handle)


def load_branch_features(branch_name, dataset_name, split_name, pooling, machine, save_path):
    if branch_name == "beats_mono":
        return load_feature_layers(save_path, "beats_ft1", dataset_name, split_name, pooling, machine)
    if branch_name == "beats_ch1":
        return load_feature_layers(save_path, "beats_ft1_ch1", dataset_name, split_name, pooling, machine)
    if branch_name == "beats_ch2":
        return load_feature_layers(save_path, "beats_ft1_ch2", dataset_name, split_name, pooling, machine)
    if branch_name == "beats_absdiff":
        ch1 = load_feature_layers(save_path, "beats_ft1_ch1", dataset_name, split_name, pooling, machine)
        ch2 = load_feature_layers(save_path, "beats_ft1_ch2", dataset_name, split_name, pooling, machine)
        return torch.abs(ch1 - ch2)
    if branch_name == "beats_ch1_minus_absdiff":
        ch1 = load_feature_layers(save_path, "beats_ft1_ch1", dataset_name, split_name, pooling, machine)
        ch2 = load_feature_layers(save_path, "beats_ft1_ch2", dataset_name, split_name, pooling, machine)
        return ch1 - torch.abs(ch1 - ch2)
    if branch_name == "beats_diff":
        ch1 = load_feature_layers(save_path, "beats_ft1_ch1", dataset_name, split_name, pooling, machine)
        ch2 = load_feature_layers(save_path, "beats_ft1_ch2", dataset_name, split_name, pooling, machine)
        return ch1 - ch2
    if branch_name == "beats_embedavg":
        ch1 = load_feature_layers(save_path, "beats_ft1_ch1", dataset_name, split_name, pooling, machine)
        ch2 = load_feature_layers(save_path, "beats_ft1_ch2", dataset_name, split_name, pooling, machine)
        return (ch1 + ch2) / 2
    if branch_name == "beats_wavabsdiff":
        return load_feature_layers(save_path, "beats_ft1_wavabsdiff", dataset_name, split_name, pooling, machine)
    raise ValueError(f"Unsupported branch: {branch_name}")


def parse_values(text):
    return [float(value) for value in text.split(",") if value]


def parse_combo(text):
    branches = [branch.strip() for branch in text.split("+") if branch.strip()]
    if not branches:
        raise ValueError(f"Empty combo: {text}")
    return branches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", default="dcase2026")
    parser.add_argument("--train_split", default="train")
    parser.add_argument("--eval_split", default="test")
    parser.add_argument("--pooling", default="temporal")
    parser.add_argument("--save_path", default="train_features")
    parser.add_argument(
        "--branches",
        default="beats_mono,beats_ch1,beats_ch2,beats_absdiff,beats_diff,beats_embedavg,beats_wavabsdiff",
    )
    parser.add_argument(
        "--combos",
        default=(
            "beats_mono;"
            "beats_ch1;"
            "beats_ch2;"
            "beats_absdiff;"
            "beats_embedavg;"
            "beats_ch1+beats_ch2;"
            "beats_ch1+beats_absdiff;"
            "beats_ch1+beats_diff;"
            "beats_ch1+beats_embedavg;"
            "beats_ch1+beats_absdiff+beats_ch2;"
            "beats_ch1+beats_absdiff+beats_embedavg;"
            "beats_ch1+beats_absdiff+beats_wavabsdiff"
        ),
    )
    parser.add_argument("--secondary_values", default="0.0,0.25,0.5,0.75,1.0,1.25,1.5,1.75,2.0,2.5,3.0")
    parser.add_argument("--tertiary_values", default="0.0,0.1,0.25,0.5,0.75,1.0")
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()

    all_branches = [branch.strip() for branch in args.branches.split(",") if branch.strip()]
    combos = [parse_combo(combo) for combo in args.combos.split(";") if combo.strip()]
    datasets = get_dcase2026(args.train_split)
    train_data = datasets["train"]
    test_data = datasets[args.eval_split]
    machine_names = np.unique(train_data["machine_names"])

    per_machine_scores = {machine: {} for machine in machine_names}
    per_machine_meta = {}
    branch_best_rows = []

    for machine in machine_names:
        print(f"Scoring BEATs branch layers for {machine}")
        train_machine_mask = np.array(train_data["machine_names"]) == machine
        test_machine_mask = np.array(test_data["machine_names"]) == machine
        train_source_mask = np.array(train_data["source_list"])[train_machine_mask] == "source"
        train_source_indexes = torch.from_numpy(np.where(train_source_mask)[0])
        train_target_indexes = torch.from_numpy(np.where(~train_source_mask)[0])
        source_list_machine = np.array(test_data["source_list"])[test_machine_mask].reshape(-1) == "source"
        gt_list = np.asarray(test_data["label_list"])[test_machine_mask].reshape(-1)
        per_machine_meta[machine] = {"source_list_machine": source_list_machine, "gt_list": gt_list}

        for branch in all_branches:
            train_layers = load_branch_features(branch, args.dataset_name, args.train_split, args.pooling, machine, args.save_path)
            test_layers = load_branch_features(branch, args.dataset_name, args.eval_split, args.pooling, machine, args.save_path)
            layer_rows = []
            layer_scores = []
            for layer_index, (train_features, test_features) in enumerate(zip(train_layers, test_layers), start=1):
                scores = best_graph_density_score(
                    train_features,
                    test_features,
                    train_source_indexes,
                    train_target_indexes,
                )
                scores = domain_wise_zscore(scores, source_list_machine)
                row = evaluate_variant(gt_list, source_list_machine, scores)
                row.update({"machine": machine, "branch": branch, "layer": layer_index})
                layer_rows.append(row)
                layer_scores.append(scores)
            best_idx = int(np.argmax([row["official_score"] for row in layer_rows]))
            per_machine_scores[machine][branch] = layer_scores[best_idx]
            branch_best_rows.append(layer_rows[best_idx])

    secondary_values = parse_values(args.secondary_values)
    tertiary_values = parse_values(args.tertiary_values)
    grid_rows = []
    for combo in combos:
        if len(combo) == 1:
            weight_sets = [{combo[0]: 1.0}]
        elif len(combo) == 2:
            weight_sets = [{combo[0]: 1.0, combo[1]: value} for value in secondary_values if value > 0]
        else:
            weight_sets = [
                {combo[0]: 1.0, combo[1]: secondary, combo[2]: tertiary}
                for secondary, tertiary in itertools.product(secondary_values, tertiary_values)
                if secondary > 0 and tertiary > 0
            ]

        for weights in weight_sets:
            raw_weights = np.array([weights[branch] for branch in combo], dtype=float)
            machine_rows = []
            for machine in machine_names:
                stacked = np.stack([per_machine_scores[machine][branch] for branch in combo], axis=0)
                scores = np.average(stacked, axis=0, weights=raw_weights)
                meta = per_machine_meta[machine]
                row = evaluate_variant(meta["gt_list"], meta["source_list_machine"], scores)
                row.update({"machine": machine})
                machine_rows.append(row)
            summary = summarize_metric_rows(machine_rows)
            summary.update({f"w_{branch}": weights.get(branch, 0.0) for branch in all_branches})
            summary["combo"] = "+".join(combo)
            grid_rows.append(summary)

    output_dir = args.output_dir or os.path.join(
        "out",
        f"{args.dataset_name}_test",
        "beats_channel_grid",
        f"log_{time.strftime('%Y%m%d-%H%M%S')}",
    )
    os.makedirs(output_dir, exist_ok=True)
    branch_best = pd.DataFrame(branch_best_rows)
    branch_best.to_csv(os.path.join(output_dir, "branch_best_each_machine.csv"), index=False)
    branch_summary = branch_best.groupby("branch").apply(summarize_metric_rows).apply(pd.Series)
    branch_summary = branch_summary.sort_values("official_score", ascending=False)
    branch_summary.to_csv(os.path.join(output_dir, "branch_summary.csv"))

    grid = pd.DataFrame(grid_rows)
    grid = grid.sort_values("official_score", ascending=False)
    grid.to_csv(os.path.join(output_dir, "beats_channel_grid_results.csv"), index=False)
    print("Branch summary:")
    print(branch_summary)
    print("Top channel combinations:")
    keep_cols = ["combo", "official_score", "auc_source", "auc_target", "pauc"] + [f"w_{branch}" for branch in all_branches]
    print(grid[keep_cols].head(20).to_string(index=False))
    print(f"Save log to {output_dir}")


if __name__ == "__main__":
    main()
