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


def build_joint_graph_memory(H_s, H_t, k_graph=5, alpha=0.2, directed=False):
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
    if not directed:
        adjacency = ((adjacency + adjacency.T) > 0).to(dtype=H_all.dtype)
    adjacency = adjacency + torch.eye(num_nodes, dtype=H_all.dtype, device=H_all.device)

    degree = adjacency.sum(dim=1).clamp_min(torch.finfo(H_all.dtype).eps)
    degree_inv_sqrt = degree.pow(-0.5)
    A_norm = degree_inv_sqrt[:, None] * adjacency * degree_inv_sqrt[None, :]
    H_graph = (1 - alpha) * H_all + alpha * (A_norm @ H_all)
    return H_graph[:source_size], H_graph[source_size:]


def knn_score(train_features, test_features, train_source_indexes, train_target_indexes, top_k, graph_k, graph_alpha, graph_directed=False):
    source_memory = train_features[train_source_indexes]
    target_memory = train_features[train_target_indexes]
    source_memory, target_memory = build_joint_graph_memory(source_memory, target_memory, graph_k, graph_alpha, directed=graph_directed)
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


def summarize(rows, save_dir, suffix):
    df_log = pd.DataFrame(rows)
    df_log.to_csv(os.path.join(save_dir, f"result_{suffix}.csv"), index=False)
    best_each_machine = df_log.loc[df_log.groupby("machine")["official_score"].idxmax()]
    final = pd.DataFrame([{
        "auc_source": hmean(best_each_machine["auc_source"]),
        "auc_target": hmean(best_each_machine["auc_target"]),
        "pauc": hmean(best_each_machine["pauc"]),
        "official_score": compute_global_official_score(best_each_machine),
    }])
    final.to_csv(os.path.join(save_dir, f"final_best_score_{suffix}.csv"), index=False)
    best_each_machine.to_csv(os.path.join(save_dir, f"best_each_machine_{suffix}.csv"), index=False)
    return final.iloc[0].to_dict()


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
    if branch_name == "beats_ch2":
        return load_feature_layers(save_path, "beats_ft1_ch2", dataset_name, split_name, pooling, machine)
    if branch_name == "beats_absdiff":
        ch1 = load_feature_layers(save_path, "beats_ft1_ch1", dataset_name, split_name, pooling, machine)
        ch2 = load_feature_layers(save_path, "beats_ft1_ch2", dataset_name, split_name, pooling, machine)
        return torch.abs(ch1 - ch2)
    if branch_name == "beats_diff":
        ch1 = load_feature_layers(save_path, "beats_ft1_ch1", dataset_name, split_name, pooling, machine)
        ch2 = load_feature_layers(save_path, "beats_ft1_ch2", dataset_name, split_name, pooling, machine)
        return ch1 - ch2
    if branch_name == "beats_mono":
        return load_feature_layers(save_path, "beats_ft1", dataset_name, split_name, pooling, machine)
    if branch_name == "ced_tiny":
        return load_feature_layers(save_path, "ced-tiny", dataset_name, split_name, pooling, machine)
    if branch_name == "ced_tiny_ch1":
        return load_feature_layers(save_path, "ced-tiny_ch1", dataset_name, split_name, pooling, machine)
    if branch_name == "ced_tiny_ch2":
        return load_feature_layers(save_path, "ced-tiny_ch2", dataset_name, split_name, pooling, machine)
    if branch_name == "ced_tiny_absdiff":
        ch1 = load_feature_layers(save_path, "ced-tiny_ch1", dataset_name, split_name, pooling, machine)
        ch2 = load_feature_layers(save_path, "ced-tiny_ch2", dataset_name, split_name, pooling, machine)
        return torch.abs(ch1 - ch2)
    if branch_name == "m2d_clap":
        return load_feature_layers(save_path, "m2d-clap", dataset_name, split_name, pooling, machine)
    raise ValueError(f"Unsupported branch: {branch_name}")


def parse_branch_weights(weight_specs):
    weights = {}
    for spec in weight_specs:
        if "=" not in spec:
            raise ValueError(f"Weight spec must be name=value, got: {spec}")
        name, value = spec.split("=", 1)
        weights[name] = float(value)
    return weights


parser = argparse.ArgumentParser()
parser.add_argument("--dataset_name", type=str, default="dcase2026")
parser.add_argument("--train_split", type=str, default="train")
parser.add_argument("--eval_split", type=str, default="test")
parser.add_argument("--pooling", type=str, default="temporal")
parser.add_argument("--save_path", type=str, default="train_features")
parser.add_argument("--top_k", type=int, default=1)
parser.add_argument("--graph_k", type=int, default=5)
parser.add_argument("--graph_alpha", type=float, default=0.2)
parser.add_argument("--graph_directed", action="store_true", default=False)
parser.add_argument("--branches", nargs="+", default=["beats_ch1", "beats_absdiff", "ced_tiny", "m2d_clap"])
parser.add_argument("--weights", nargs="*", default=[])
parser.add_argument("--machines", nargs="*", default=None)
args = parser.parse_args()

datasets = get_dcase2026(args.train_split)
train_data = datasets["train"]
test_data = datasets[args.eval_split]
machine_names = np.unique(train_data["machine_names"])
if args.machines is not None:
    machine_names = np.array([machine for machine in machine_names if machine in args.machines])

save_dir = (
    f"out/{args.dataset_name}_test/score_ensemble/"
    f"branches{'-'.join(args.branches)}_topk{args.top_k}_jointgraph_k{args.graph_k}_alpha{args.graph_alpha}_"
    f"directed{args.graph_directed}/"
    f"weights{'-'.join(args.weights) if args.weights else 'equal'}/"
    f"log_{time.strftime('%Y%m%d-%H%M%S')}"
)
os.makedirs(save_dir, exist_ok=True)

branch_logs = {branch: [] for branch in args.branches}
ensemble_logs = {"ensemble_equal": []}
weighted_branch_weights = parse_branch_weights(args.weights)
if weighted_branch_weights:
    ensemble_logs["ensemble_weighted"] = []
ensemble_logs["ensemble_branch_best_equal"] = []
if weighted_branch_weights:
    ensemble_logs["ensemble_branch_best_weighted"] = []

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
        for layer_index, (train_features, test_features) in enumerate(zip(train_layers, test_layers), start=1):
            scores = knn_score(
                train_features,
                test_features,
                train_source_indexes,
                train_target_indexes,
                args.top_k,
                args.graph_k,
                args.graph_alpha,
                args.graph_directed,
            )
            scores = domain_wise_zscore(scores, source_list_machine)
            branch_layer_scores[branch].append(scores)
            row = evaluate_variant(gt_list, source_list_machine, scores)
            row.update({"layer": layer_index, "machine": class_name})
            branch_logs[branch].append(row)
            branch_layer_rows.append(row)
        best_layer_index = int(np.argmax([row["official_score"] for row in branch_layer_rows]))
        branch_best_scores[branch] = branch_layer_scores[branch][best_layer_index]

    for layer_index in range(1, max_layers + 1):
        stacked = np.stack([branch_layer_scores[branch][layer_index - 1] for branch in args.branches], axis=0)
        scores_equal = stacked.mean(axis=0)
        row = evaluate_variant(gt_list, source_list_machine, scores_equal)
        row.update({"layer": layer_index, "machine": class_name})
        ensemble_logs["ensemble_equal"].append(row)

        if weighted_branch_weights:
            raw_weights = np.array([weighted_branch_weights.get(branch, 0.0) for branch in args.branches], dtype=float)
            if raw_weights.sum() <= 0:
                raise ValueError("At least one selected branch must have positive weight.")
            scores_weighted = np.average(stacked, axis=0, weights=raw_weights)
            row = evaluate_variant(gt_list, source_list_machine, scores_weighted)
            row.update({"layer": layer_index, "machine": class_name})
            ensemble_logs["ensemble_weighted"].append(row)

    stacked_best = np.stack([branch_best_scores[branch] for branch in args.branches], axis=0)
    scores_best_equal = stacked_best.mean(axis=0)
    row = evaluate_variant(gt_list, source_list_machine, scores_best_equal)
    row.update({"layer": "branch_best", "machine": class_name})
    ensemble_logs["ensemble_branch_best_equal"].append(row)

    if weighted_branch_weights:
        raw_weights = np.array([weighted_branch_weights.get(branch, 0.0) for branch in args.branches], dtype=float)
        if raw_weights.sum() <= 0:
            raise ValueError("At least one selected branch must have positive weight.")
        scores_best_weighted = np.average(stacked_best, axis=0, weights=raw_weights)
        row = evaluate_variant(gt_list, source_list_machine, scores_best_weighted)
        row.update({"layer": "branch_best", "machine": class_name})
        ensemble_logs["ensemble_branch_best_weighted"].append(row)

summary_rows = []
for suffix, rows in {**branch_logs, **ensemble_logs}.items():
    final = summarize(rows, save_dir, suffix)
    final["scoring"] = suffix
    summary_rows.append(final)

summary = pd.DataFrame(summary_rows)[["scoring", "auc_source", "auc_target", "pauc", "official_score"]]
summary = summary.sort_values("official_score", ascending=False)
summary.to_csv(os.path.join(save_dir, "summary.csv"), index=False)
print(summary)
print(f"Save log to {save_dir}")
