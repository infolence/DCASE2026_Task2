import argparse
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


def build_joint_graph_memory(H_s, H_t, k_graph=5, alpha=0.2):
    H_s = torch.flatten(H_s, 1)
    H_t = torch.flatten(H_t, 1)
    source_size = H_s.size(0)
    H_all = torch.cat([H_s, H_t], dim=0)
    num_nodes = H_all.size(0)
    if num_nodes <= 1:
        return H_s, H_t

    k_graph = min(k_graph, num_nodes - 1)
    graph_features = torch.nn.functional.normalize(H_all, p=2, dim=1)
    similarity = graph_features @ graph_features.T
    similarity.fill_diagonal_(-torch.inf)
    knn_indexes = torch.topk(similarity, k=k_graph, dim=1, largest=True).indices

    adjacency = torch.zeros(num_nodes, num_nodes, dtype=H_all.dtype, device=H_all.device)
    adjacency.scatter_(1, knn_indexes, 1.0)
    adjacency = ((adjacency + adjacency.T) > 0).to(dtype=H_all.dtype)
    adjacency = adjacency + torch.eye(num_nodes, dtype=H_all.dtype, device=H_all.device)

    degree = adjacency.sum(dim=1).clamp_min(torch.finfo(H_all.dtype).eps)
    degree_inv_sqrt = degree.pow(-0.5)
    A_norm = degree_inv_sqrt[:, None] * adjacency * degree_inv_sqrt[None, :]
    H_graph = (1 - alpha) * H_all + alpha * (A_norm @ H_all)
    return H_graph[:source_size], H_graph[source_size:]


def knn_score(train_features, test_features, train_source_indexes, train_target_indexes, top_k, graph_k, graph_alpha):
    source_memory = train_features[train_source_indexes]
    target_memory = train_features[train_target_indexes]
    source_memory, target_memory = build_joint_graph_memory(source_memory, target_memory, graph_k, graph_alpha)
    source_dist = calc_dist_matrix(test_features, source_memory)
    target_dist = calc_dist_matrix(test_features, target_memory)
    topk_source, _ = torch.topk(source_dist, k=top_k, dim=1, largest=False)
    topk_target, _ = torch.topk(target_dist, k=top_k, dim=1, largest=False)
    return np.minimum(topk_source.mean(1).cpu().numpy(), topk_target.mean(1).cpu().numpy())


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


def summarize(rows):
    df_log = pd.DataFrame(rows)
    best_each_machine = df_log.loc[df_log.groupby("machine")["official_score"].idxmax()]
    return {
        "auc_source": hmean(best_each_machine["auc_source"]),
        "auc_target": hmean(best_each_machine["auc_target"]),
        "pauc": hmean(best_each_machine["pauc"]),
        "official_score": compute_global_official_score(best_each_machine),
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
    if branch_name == "beats_ch1":
        return load_feature_layers(save_path, "beats_ft1_ch1", dataset_name, split_name, pooling, machine)
    if branch_name == "beats_absdiff":
        ch1 = load_feature_layers(save_path, "beats_ft1_ch1", dataset_name, split_name, pooling, machine)
        ch2 = load_feature_layers(save_path, "beats_ft1_ch2", dataset_name, split_name, pooling, machine)
        return torch.abs(ch1 - ch2)
    if branch_name == "ced_tiny_absdiff":
        ch1 = load_feature_layers(save_path, "ced-tiny_ch1", dataset_name, split_name, pooling, machine)
        ch2 = load_feature_layers(save_path, "ced-tiny_ch2", dataset_name, split_name, pooling, machine)
        return torch.abs(ch1 - ch2)
    raise ValueError(f"Unsupported branch: {branch_name}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, default="dcase2026")
    parser.add_argument("--train_split", type=str, default="train")
    parser.add_argument("--eval_split", type=str, default="test")
    parser.add_argument("--pooling", type=str, default="temporal")
    parser.add_argument("--save_path", type=str, default="train_features")
    parser.add_argument("--top_k", type=int, default=1)
    parser.add_argument("--graph_k", type=int, default=5)
    parser.add_argument("--graph_alpha", type=float, default=0.2)
    parser.add_argument("--branches", nargs="+", default=["beats_ch1", "beats_absdiff", "ced_tiny_absdiff"])
    parser.add_argument("--beats_ch1_weights", nargs="+", type=float, default=[1.0])
    parser.add_argument("--beats_absdiff_weights", nargs="+", type=float, default=[0.5, 0.75, 1.0, 1.25, 1.5])
    parser.add_argument("--ced_weights", nargs="+", type=float, default=[0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0])
    parser.add_argument("--machines", nargs="*", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    datasets = get_dcase2026(args.train_split)
    train_data = datasets["train"]
    test_data = datasets[args.eval_split]
    machine_names = np.unique(train_data["machine_names"])
    if args.machines is not None:
        machine_names = np.array([machine for machine in machine_names if machine in args.machines])

    save_dir = (
        f"out/{args.dataset_name}_test/score_weight_sweep/"
        f"branches{'-'.join(args.branches)}_topk{args.top_k}_jointgraph_k{args.graph_k}_alpha{args.graph_alpha}/"
        f"log_{time.strftime('%Y%m%d-%H%M%S')}"
    )
    os.makedirs(save_dir, exist_ok=True)

    weight_grid = [
        {
            "beats_ch1": beats_ch1_weight,
            "beats_absdiff": beats_absdiff_weight,
            "ced_tiny_absdiff": ced_weight,
        }
        for beats_ch1_weight in args.beats_ch1_weights
        for beats_absdiff_weight in args.beats_absdiff_weights
        for ced_weight in args.ced_weights
    ]
    rows_by_key = {("same_layer_weighted", idx): [] for idx in range(len(weight_grid))}
    rows_by_key.update({("branch_best_weighted", idx): [] for idx in range(len(weight_grid))})

    for class_name in machine_names:
        print(f"class name: {class_name}")
        train_machine_mask = np.array(train_data["machine_names"]) == class_name
        test_machine_mask = np.array(test_data["machine_names"]) == class_name
        train_source_mask = np.array(train_data["source_list"])[train_machine_mask] == "source"
        train_source_indexes = torch.from_numpy(np.where(train_source_mask)[0])
        train_target_indexes = torch.from_numpy(np.where(~train_source_mask)[0])
        source_list_machine = np.array(test_data["source_list"])[test_machine_mask].reshape(-1) == "source"
        gt_list = np.asarray(test_data["label_list"])[test_machine_mask].reshape(-1)

        branch_layer_scores = {}
        branch_best_scores = {}
        max_layers = None
        for branch in args.branches:
            train_layers = load_branch_features(branch, args.dataset_name, args.train_split, args.pooling, class_name, args.save_path)
            test_layers = load_branch_features(branch, args.dataset_name, args.eval_split, args.pooling, class_name, args.save_path)
            max_layers = len(train_layers) if max_layers is None else min(max_layers, len(train_layers))
            branch_layer_scores[branch] = []
            branch_layer_rows = []
            for train_features, test_features in zip(train_layers, test_layers):
                scores = knn_score(
                    train_features,
                    test_features,
                    train_source_indexes,
                    train_target_indexes,
                    args.top_k,
                    args.graph_k,
                    args.graph_alpha,
                )
                scores = domain_wise_zscore(scores, source_list_machine)
                branch_layer_scores[branch].append(scores)
                branch_layer_rows.append(evaluate_variant(gt_list, source_list_machine, scores))
            best_layer_index = int(np.argmax([row["official_score"] for row in branch_layer_rows]))
            branch_best_scores[branch] = branch_layer_scores[branch][best_layer_index]

        for weight_idx, weights in enumerate(weight_grid):
            raw_weights = np.array([weights[branch] for branch in args.branches], dtype=float)
            if raw_weights.sum() <= 0:
                continue

            for layer_index in range(max_layers):
                stacked = np.stack([branch_layer_scores[branch][layer_index] for branch in args.branches], axis=0)
                scores = np.average(stacked, axis=0, weights=raw_weights)
                row = evaluate_variant(gt_list, source_list_machine, scores)
                row.update({"machine": class_name, "layer": layer_index + 1})
                rows_by_key[("same_layer_weighted", weight_idx)].append(row)

            stacked = np.stack([branch_best_scores[branch] for branch in args.branches], axis=0)
            scores = np.average(stacked, axis=0, weights=raw_weights)
            row = evaluate_variant(gt_list, source_list_machine, scores)
            row.update({"machine": class_name, "layer": "branch_best"})
            rows_by_key[("branch_best_weighted", weight_idx)].append(row)

    summary_rows = []
    for (scoring, weight_idx), rows in rows_by_key.items():
        if not rows:
            continue
        final = summarize(rows)
        weights = weight_grid[weight_idx]
        final.update({
            "scoring": scoring,
            "beats_ch1_weight": weights["beats_ch1"],
            "beats_absdiff_weight": weights["beats_absdiff"],
            "ced_tiny_absdiff_weight": weights["ced_tiny_absdiff"],
        })
        summary_rows.append(final)

    summary = pd.DataFrame(summary_rows)
    summary = summary[[
        "scoring",
        "beats_ch1_weight",
        "beats_absdiff_weight",
        "ced_tiny_absdiff_weight",
        "auc_source",
        "auc_target",
        "pauc",
        "official_score",
    ]]
    summary = summary.sort_values("official_score", ascending=False)
    summary.to_csv(os.path.join(save_dir, "weight_sweep_summary.csv"), index=False)
    print(summary.head(20).to_string(index=False))
    print(f"Save log to {save_dir}")


if __name__ == "__main__":
    main()
