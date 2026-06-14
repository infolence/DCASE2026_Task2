import argparse
import hashlib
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


def build_single_graph_memory(H, k_graph=5, alpha=0.2, directed=False):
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
    if not directed:
        adjacency = ((adjacency + adjacency.T) > 0).to(dtype=H.dtype)
    adjacency = adjacency + torch.eye(num_nodes, dtype=H.dtype, device=H.device)

    degree = adjacency.sum(dim=1).clamp_min(torch.finfo(H.dtype).eps)
    degree_inv_sqrt = degree.pow(-0.5)
    A_norm = degree_inv_sqrt[:, None] * adjacency * degree_inv_sqrt[None, :]
    return (1 - alpha) * H + alpha * (A_norm @ H)


def build_separate_graph_memory(H_s, H_t, k_graph=5, alpha=0.2, directed=False):
    return (
        build_single_graph_memory(H_s, k_graph=k_graph, alpha=alpha, directed=directed),
        build_single_graph_memory(H_t, k_graph=k_graph, alpha=alpha, directed=directed),
    )


def row_normalize(adjacency):
    row_sum = adjacency.sum(dim=1, keepdim=True)
    return adjacency / row_sum.clamp_min(torch.finfo(adjacency.dtype).eps)


def build_binary_knn_adjacency(features, k, directed=False, add_self_loop=True):
    num_nodes = features.size(0)
    adjacency = torch.zeros(num_nodes, num_nodes, dtype=features.dtype, device=features.device)
    if num_nodes <= 1:
        if add_self_loop and num_nodes == 1:
            adjacency.fill_(1.0)
        return adjacency

    k = min(k, num_nodes - 1)
    graph_features = torch.nn.functional.normalize(features, p=2, dim=1)
    similarity = graph_features @ graph_features.T
    similarity.fill_diagonal_(-torch.inf)
    knn_indexes = torch.topk(similarity, k=k, dim=1, largest=True).indices
    adjacency.scatter_(1, knn_indexes, 1.0)
    if not directed:
        adjacency = ((adjacency + adjacency.T) > 0).to(dtype=features.dtype)
    if add_self_loop:
        adjacency = adjacency + torch.eye(num_nodes, dtype=features.dtype, device=features.device)
    return adjacency


def build_similarity_knn_adjacency(features, k, tau, directed=False):
    num_nodes = features.size(0)
    adjacency = torch.zeros(num_nodes, num_nodes, dtype=features.dtype, device=features.device)
    if num_nodes <= 1:
        return adjacency

    k = min(k, num_nodes - 1)
    graph_features = torch.nn.functional.normalize(features, p=2, dim=1)
    similarity = graph_features @ graph_features.T
    similarity.fill_diagonal_(-torch.inf)
    knn_values, knn_indexes = torch.topk(similarity, k=k, dim=1, largest=True)

    if directed:
        weights = torch.softmax(knn_values / tau, dim=1)
        adjacency.scatter_(1, knn_indexes, weights)
        return adjacency

    neighbor_mask = torch.zeros(num_nodes, num_nodes, dtype=torch.bool, device=features.device)
    neighbor_mask.scatter_(1, knn_indexes, True)
    neighbor_mask = neighbor_mask | neighbor_mask.T
    logits = torch.where(neighbor_mask, similarity / tau, torch.full_like(similarity, -torch.inf))
    logits = torch.where(torch.isfinite(logits).any(dim=1, keepdim=True), logits, torch.zeros_like(logits))
    weights = torch.softmax(logits, dim=1)
    return torch.where(neighbor_mask, weights, torch.zeros_like(weights))


def build_target_full_adjacency(H_t, weighting="binary", tau=0.1):
    num_target = H_t.size(0)
    if weighting == "binary":
        return torch.ones(num_target, num_target, dtype=H_t.dtype, device=H_t.device)
    if weighting != "similarity":
        raise ValueError(f"Unsupported graph_weighting: {weighting}")
    adjacency = torch.zeros(num_target, num_target, dtype=H_t.dtype, device=H_t.device)
    if num_target <= 1:
        return adjacency
    target_features = torch.nn.functional.normalize(H_t, p=2, dim=1)
    similarity = target_features @ target_features.T
    neighbor_mask = ~torch.eye(num_target, dtype=torch.bool, device=H_t.device)
    logits = torch.where(neighbor_mask, similarity / tau, torch.full_like(similarity, -torch.inf))
    weights = torch.softmax(logits, dim=1)
    return torch.where(neighbor_mask, weights, torch.zeros_like(weights))


def build_target_source_bridge_adjacency(H_t, H_s, k_ts, weighting="binary", tau=0.1):
    num_target = H_t.size(0)
    num_source = H_s.size(0)
    adjacency = torch.zeros(num_target, num_source, dtype=H_t.dtype, device=H_t.device)
    if num_target == 0 or num_source == 0:
        return adjacency

    k_ts = min(k_ts, num_source)
    target_features = torch.nn.functional.normalize(H_t, p=2, dim=1)
    source_features = torch.nn.functional.normalize(H_s, p=2, dim=1)
    similarity = target_features @ source_features.T
    bridge_values, bridge_indexes = torch.topk(similarity, k=k_ts, dim=1, largest=True)
    if weighting == "binary":
        adjacency.scatter_(1, bridge_indexes, 1.0)
    elif weighting == "similarity":
        weights = torch.softmax(bridge_values / tau, dim=1)
        adjacency.scatter_(1, bridge_indexes, weights)
    else:
        raise ValueError(f"Unsupported graph_weighting: {weighting}")
    return adjacency


def build_relation_aware_graph(H_s, H_t, k_ss=5, tt_mode="full", k_tt=5, k_ts=10, weighting="binary", tau=0.1):
    if weighting == "binary":
        A_ss = build_binary_knn_adjacency(H_s, k_ss, directed=False, add_self_loop=True)
    elif weighting == "similarity":
        A_ss = build_similarity_knn_adjacency(H_s, k_ss, tau=tau, directed=False)
    else:
        raise ValueError(f"Unsupported graph_weighting: {weighting}")

    num_target = H_t.size(0)
    if tt_mode == "full":
        A_tt = build_target_full_adjacency(H_t, weighting=weighting, tau=tau)
    elif tt_mode == "knn":
        if weighting == "binary":
            A_tt = build_binary_knn_adjacency(H_t, k_tt, directed=False, add_self_loop=True)
        else:
            A_tt = build_similarity_knn_adjacency(H_t, k_tt, tau=tau, directed=False)
    else:
        raise ValueError(f"Unsupported tt_mode: {tt_mode}")

    A_ts = build_target_source_bridge_adjacency(H_t, H_s, k_ts, weighting=weighting, tau=tau)
    return row_normalize(A_ss), row_normalize(A_tt), row_normalize(A_ts)


def relation_aware_propagation(
    H_s,
    H_t,
    alpha=0.2,
    k_ss=5,
    tt_mode="full",
    k_tt=5,
    k_ts=10,
    w_ts=0.1,
    graph_weighting="binary",
    graph_tau=0.1,
):
    H_s = torch.flatten(H_s, 1).float()
    H_t = torch.flatten(H_t, 1).float()
    w_tt = 1.0 - w_ts
    A_ss, A_tt, A_ts = build_relation_aware_graph(
        H_s,
        H_t,
        k_ss=k_ss,
        tt_mode=tt_mode,
        k_tt=k_tt,
        k_ts=k_ts,
        weighting=graph_weighting,
        tau=graph_tau,
    )

    assert A_ss.shape == (H_s.size(0), H_s.size(0))
    assert A_tt.shape == (H_t.size(0), H_t.size(0))
    assert A_ts.shape == (H_t.size(0), H_s.size(0))

    Hs_refined = (1 - alpha) * H_s + alpha * (A_ss @ H_s)
    Ht_refined = (1 - alpha) * H_t + alpha * (w_tt * (A_tt @ H_t) + w_ts * (A_ts @ H_s))
    assert Hs_refined.shape == H_s.shape
    assert Ht_refined.shape == H_t.shape
    return Hs_refined, Ht_refined


def refine_memory(
    source_memory,
    target_memory,
    graph_mode,
    graph_k,
    graph_alpha,
    graph_directed=False,
    k_ss=5,
    tt_mode="full",
    k_tt=5,
    k_ts=10,
    w_ts=0.1,
    graph_weighting="binary",
    graph_tau=0.1,
):
    if graph_mode == "joint":
        return build_joint_graph_memory(source_memory, target_memory, graph_k, graph_alpha, directed=graph_directed)
    if graph_mode == "separate":
        return build_separate_graph_memory(source_memory, target_memory, graph_k, graph_alpha, directed=graph_directed)
    if graph_mode == "relation_aware":
        return relation_aware_propagation(
            source_memory,
            target_memory,
            alpha=graph_alpha,
            k_ss=k_ss,
            tt_mode=tt_mode,
            k_tt=k_tt,
            k_ts=k_ts,
            w_ts=w_ts,
            graph_weighting=graph_weighting,
            graph_tau=graph_tau,
        )
    if graph_mode == "none":
        return torch.flatten(source_memory, 1).float(), torch.flatten(target_memory, 1).float()
    raise ValueError(f"Unsupported graph_mode: {graph_mode}")


def attach_test_to_refined_memory(test_features, source_memory, target_memory, k_attach=5, alpha=0.2, weighting="binary", tau=0.1):
    test_features = torch.flatten(test_features, 1).float()
    memory = torch.cat([source_memory, target_memory], dim=0).float()
    if memory.size(0) == 0 or k_attach <= 0 or alpha <= 0:
        return test_features

    k_attach = min(k_attach, memory.size(0))
    test_graph_features = torch.nn.functional.normalize(test_features, p=2, dim=1)
    memory_graph_features = torch.nn.functional.normalize(memory, p=2, dim=1)
    similarity = test_graph_features @ memory_graph_features.T
    neighbor_values, neighbor_indexes = torch.topk(similarity, k=k_attach, dim=1, largest=True)

    if weighting == "binary":
        weights = torch.full_like(neighbor_values, 1.0 / k_attach)
    elif weighting == "similarity":
        weights = torch.softmax(neighbor_values / tau, dim=1)
    else:
        raise ValueError(f"Unsupported test_attach_weighting: {weighting}")

    neighbor_features = memory[neighbor_indexes]
    message = (weights.unsqueeze(-1) * neighbor_features).sum(dim=1)
    return (1 - alpha) * test_features + alpha * message


def compute_memory_density(memory, k_density=5):
    memory = torch.flatten(memory, 1).float()
    num_nodes = memory.size(0)
    if num_nodes <= 1:
        return torch.ones(num_nodes, dtype=memory.dtype, device=memory.device)

    k_density = min(k_density, num_nodes - 1)
    dist = calc_dist_matrix(memory, memory)
    dist.fill_diagonal_(torch.inf)
    nearest_dist, _ = torch.topk(dist, k=k_density, dim=1, largest=False)
    return nearest_dist.mean(dim=1)


def memory_knn_score(
    test_features,
    memory,
    top_k=1,
    density_normalize=False,
    density_k=5,
    density=None,
    density_gamma=1.0,
    density_mode="divide",
):
    dist = calc_dist_matrix(test_features, memory)
    topk_dist, topk_indexes = torch.topk(dist, k=top_k, dim=1, largest=False)
    if not density_normalize:
        return topk_dist.mean(1)

    if density is None:
        density = compute_memory_density(memory, k_density=density_k)
    topk_density = density[topk_indexes].clamp_min(torch.finfo(topk_dist.dtype).eps)
    if density_mode == "divide":
        return (topk_dist / topk_density.pow(density_gamma)).mean(1)
    if density_mode == "subtract":
        return (topk_dist - topk_density).mean(1)
    raise ValueError(f"Unsupported density_mode: {density_mode}")


def knn_score(
    train_features,
    test_features,
    train_source_indexes,
    train_target_indexes,
    top_k,
    graph_k,
    graph_alpha,
    graph_directed=False,
    graph_mode="joint",
    k_ss=5,
    tt_mode="full",
    k_tt=5,
    k_ts=10,
    w_ts=0.1,
    graph_weighting="binary",
    graph_tau=0.1,
    test_attach=False,
    test_attach_k=5,
    test_attach_alpha=None,
    test_attach_weighting="binary",
    density_normalize=False,
    density_k=5,
    density_scope="domain",
    density_gamma=1.0,
    density_mode="divide",
):
    source_memory = train_features[train_source_indexes]
    target_memory = train_features[train_target_indexes]
    source_memory, target_memory = refine_memory(
        source_memory,
        target_memory,
        graph_mode,
        graph_k,
        graph_alpha,
        graph_directed=graph_directed,
        k_ss=k_ss,
        tt_mode=tt_mode,
        k_tt=k_tt,
        k_ts=k_ts,
        w_ts=w_ts,
        graph_weighting=graph_weighting,
        graph_tau=graph_tau,
    )
    if test_attach:
        attach_alpha = graph_alpha if test_attach_alpha is None else test_attach_alpha
        test_features = attach_test_to_refined_memory(
            test_features,
            source_memory,
            target_memory,
            k_attach=test_attach_k,
            alpha=attach_alpha,
            weighting=test_attach_weighting,
            tau=graph_tau,
        )
    source_density = None
    target_density = None
    if density_normalize and density_scope == "joint":
        joint_memory = torch.cat([source_memory, target_memory], dim=0)
        joint_density = compute_memory_density(joint_memory, k_density=density_k)
        source_density = joint_density[:source_memory.size(0)]
        target_density = joint_density[source_memory.size(0):]
    elif density_scope != "domain":
        raise ValueError(f"Unsupported density_scope: {density_scope}")

    source_score = memory_knn_score(
        test_features,
        source_memory,
        top_k=top_k,
        density_normalize=density_normalize,
        density_k=density_k,
        density=source_density,
        density_gamma=density_gamma,
        density_mode=density_mode,
    )
    target_score = memory_knn_score(
        test_features,
        target_memory,
        top_k=top_k,
        density_normalize=density_normalize,
        density_k=density_k,
        density=target_density,
        density_gamma=density_gamma,
        density_mode=density_mode,
    )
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
    if branch_name == "beats_wavabsdiff":
        return load_feature_layers(save_path, "beats_ft1_wavabsdiff", dataset_name, split_name, pooling, machine)
    if branch_name == "beats_embedavg":
        ch1 = load_feature_layers(save_path, "beats_ft1_ch1", dataset_name, split_name, pooling, machine)
        ch2 = load_feature_layers(save_path, "beats_ft1_ch2", dataset_name, split_name, pooling, machine)
        return (ch1 + ch2) / 2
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
    if branch_name == "ced_tiny_embedavg":
        ch1 = load_feature_layers(save_path, "ced-tiny_ch1", dataset_name, split_name, pooling, machine)
        ch2 = load_feature_layers(save_path, "ced-tiny_ch2", dataset_name, split_name, pooling, machine)
        return (ch1 + ch2) / 2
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


def shorten_path_component(text, max_len=120):
    if len(text) <= max_len:
        return text
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()[:8]
    return f"{text[:max_len - 13]}_md5{digest}"


parser = argparse.ArgumentParser()
parser.add_argument("--dataset_name", type=str, default="dcase2026")
parser.add_argument("--train_split", type=str, default="train")
parser.add_argument("--eval_split", type=str, default="test")
parser.add_argument("--pooling", type=str, default="temporal")
parser.add_argument("--save_path", type=str, default="train_features")
parser.add_argument("--top_k", type=int, default=1)
parser.add_argument("--graph_mode", type=str, default="joint", choices=["none", "joint", "separate", "relation_aware"])
parser.add_argument("--graph_k", type=int, default=5)
parser.add_argument("--graph_alpha", type=float, default=0.2)
parser.add_argument("--graph_directed", action="store_true", default=False)
parser.add_argument("--graph_weighting", type=str, default="binary", choices=["binary", "similarity"])
parser.add_argument("--graph_tau", type=float, default=0.1)
parser.add_argument("--k_ss", type=int, default=5)
parser.add_argument("--tt_mode", type=str, default="full", choices=["full", "knn"])
parser.add_argument("--k_tt", type=int, default=5)
parser.add_argument("--k_ts", type=int, default=10)
parser.add_argument("--w_ts", type=float, default=0.1)
parser.add_argument("--test_attach", action="store_true", default=False)
parser.add_argument("--test_attach_k", type=int, default=5)
parser.add_argument("--test_attach_alpha", type=float, default=None)
parser.add_argument("--test_attach_weighting", type=str, default="binary", choices=["binary", "similarity"])
parser.add_argument("--density_normalize", action="store_true", default=False)
parser.add_argument("--density_k", type=int, default=5)
parser.add_argument("--density_scope", type=str, default="domain", choices=["domain", "joint"])
parser.add_argument("--density_gamma", type=float, default=1.0)
parser.add_argument("--density_mode", type=str, default="divide", choices=["divide", "subtract"])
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

branch_component = shorten_path_component(f"branches{'-'.join(args.branches)}_topk{args.top_k}", max_len=100)
graph_component = shorten_path_component(
    f"graphmode{args.graph_mode}_jointk{args.graph_k}_alpha{args.graph_alpha}_directed{args.graph_directed}_"
    f"weighting{args.graph_weighting}_tau{args.graph_tau}_kss{args.k_ss}_tt{args.tt_mode}_"
    f"ktt{args.k_tt}_kts{args.k_ts}_wts{args.w_ts}_testattach{args.test_attach}_"
    f"k{args.test_attach_k}_alpha{args.test_attach_alpha}_testweighting{args.test_attach_weighting}_"
    f"density{args.density_normalize}_densityk{args.density_k}_densityscope{args.density_scope}_"
    f"densitygamma{args.density_gamma}_densitymode{args.density_mode}",
    max_len=120,
)
weight_component = shorten_path_component(f"weights{'-'.join(args.weights) if args.weights else 'equal'}", max_len=120)
save_dir = os.path.join(
    "out",
    f"{args.dataset_name}_test",
    "score_ensemble",
    branch_component,
    graph_component,
    weight_component,
    f"log_{time.strftime('%Y%m%d-%H%M%S')}",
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
                graph_mode=args.graph_mode,
                k_ss=args.k_ss,
                tt_mode=args.tt_mode,
                k_tt=args.k_tt,
                k_ts=args.k_ts,
                w_ts=args.w_ts,
                graph_weighting=args.graph_weighting,
                graph_tau=args.graph_tau,
                test_attach=args.test_attach,
                test_attach_k=args.test_attach_k,
                test_attach_alpha=args.test_attach_alpha,
                test_attach_weighting=args.test_attach_weighting,
                density_normalize=args.density_normalize,
                density_k=args.density_k,
                density_scope=args.density_scope,
                density_gamma=args.density_gamma,
                density_mode=args.density_mode,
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
