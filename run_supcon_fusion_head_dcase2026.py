import argparse
import os
import pickle
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import hmean
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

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
    return {
        "auc": auc,
        "pauc": pauc,
        "auc_source": auc_source,
        "auc_target": auc_target,
        "official_score": hmean([auc_source, auc_target, pauc]),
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


def make_fusion_input(z1, z2):
    return torch.cat([z1, z2, torch.abs(z1 - z2), z1 - z2], dim=1).float()


class FusionHead(nn.Module):
    def __init__(self, input_dim, hidden_dim=512, embedding_dim=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, x):
        return torch.nn.functional.normalize(self.net(x), p=2, dim=1)


class SupConLoss(nn.Module):
    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        labels = labels.view(-1, 1)
        batch_size = labels.size(0)
        mask = torch.eq(labels, labels.T).float().to(features.device)
        logits = features @ features.T / self.temperature
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()
        logits_mask = torch.ones_like(mask) - torch.eye(batch_size, device=features.device)
        mask = mask * logits_mask

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(torch.finfo(logits.dtype).eps))
        positive_count = mask.sum(dim=1)
        valid = positive_count > 0
        mean_log_prob_pos = (mask * log_prob).sum(dim=1)[valid] / positive_count[valid]
        if mean_log_prob_pos.numel() == 0:
            return features.sum() * 0.0
        return -mean_log_prob_pos.mean()


class MaskedSupConLoss(nn.Module):
    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, positive_mask):
        positive_mask = positive_mask.float().to(features.device)
        batch_size = positive_mask.size(0)
        logits = features @ features.T / self.temperature
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()
        logits_mask = torch.ones_like(positive_mask) - torch.eye(batch_size, device=features.device)
        positive_mask = positive_mask * logits_mask

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(torch.finfo(logits.dtype).eps))
        positive_count = positive_mask.sum(dim=1)
        valid = positive_count > 0
        if valid.sum() == 0:
            return features.sum() * 0.0
        mean_log_prob_pos = (positive_mask * log_prob).sum(dim=1)[valid] / positive_count[valid]
        return -mean_log_prob_pos.mean()


def build_local_positive_mask(features, labels, k_pos=10, same_label_only=True):
    features = torch.nn.functional.normalize(features.float(), p=2, dim=1)
    labels = labels.view(-1)
    num_samples = features.size(0)
    positive_mask = torch.zeros(num_samples, num_samples, dtype=torch.bool)
    for label in labels.unique():
        label_indices = torch.where(labels == label)[0]
        if same_label_only:
            group_features = features[label_indices]
            if group_features.size(0) <= 1:
                continue
            k = min(k_pos, group_features.size(0) - 1)
            similarity = group_features @ group_features.T
            similarity.fill_diagonal_(-torch.inf)
            knn_indices = torch.topk(similarity, k=k, dim=1, largest=True).indices
            positive_mask[label_indices[:, None], label_indices[knn_indices]] = True
        else:
            similarity = features[label_indices] @ features.T
            similarity[:, label_indices] = similarity[:, label_indices].masked_fill(
                torch.eye(label_indices.numel(), dtype=torch.bool),
                -torch.inf,
            )
            k = min(k_pos, num_samples - 1)
            knn_indices = torch.topk(similarity, k=k, dim=1, largest=True).indices
            positive_mask[label_indices[:, None], knn_indices] = True
    positive_mask = positive_mask | positive_mask.T
    positive_mask.fill_diagonal_(False)
    return positive_mask


def resolve_device(device_name):
    if device_name == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device_name)


def encode_features(model, features, mean, std, device, batch_size):
    model.eval()
    encoded = []
    with torch.no_grad():
        for start in range(0, features.size(0), batch_size):
            batch = (features[start:start + batch_size].to(device) - mean) / std
            encoded.append(model(batch).cpu())
    return torch.cat(encoded, dim=0)


parser = argparse.ArgumentParser()
parser.add_argument("--dataset_name", type=str, default="dcase2026")
parser.add_argument("--train_split", type=str, default="train")
parser.add_argument("--eval_split", type=str, default="test")
parser.add_argument("--pooling", type=str, default="temporal")
parser.add_argument("--save_path", type=str, default="train_features")
parser.add_argument("--top_k", type=int, default=1)
parser.add_argument("--graph_k", type=int, default=5)
parser.add_argument("--graph_alpha", type=float, default=0.2)
parser.add_argument("--layers", nargs="*", type=int, default=[4])
parser.add_argument("--epochs", type=int, default=20)
parser.add_argument("--batch_size", type=int, default=256)
parser.add_argument("--eval_batch_size", type=int, default=512)
parser.add_argument("--hidden_dim", type=int, default=512)
parser.add_argument("--embedding_dim", type=int, default=256)
parser.add_argument("--temperature", type=float, default=0.1)
parser.add_argument("--positive_mode", choices=["machine", "local_knn"], default="local_knn")
parser.add_argument("--positive_k", type=int, default=10)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--weight_decay", type=float, default=1e-4)
parser.add_argument("--dropout", type=float, default=0.1)
parser.add_argument("--device", type=str, default="auto")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--machines", nargs="*", default=None)
args = parser.parse_args()

torch.manual_seed(args.seed)
np.random.seed(args.seed)
device = resolve_device(args.device)
print(f"device used: {device}")

datasets = get_dcase2026(args.train_split)
train_data = datasets["train"]
test_data = datasets[args.eval_split]
machine_names = np.unique(train_data["machine_names"])
if args.machines is not None:
    machine_names = np.array([machine for machine in machine_names if machine in args.machines])

save_dir = (
    f"out/{args.dataset_name}_test/supcon_fusion_head/"
    f"layers{'-'.join(map(str, args.layers))}_emb{args.embedding_dim}_hidden{args.hidden_dim}_"
    f"epochs{args.epochs}_temp{args.temperature}_pos{args.positive_mode}_k{args.positive_k}_"
    f"graphk{args.graph_k}_alpha{args.graph_alpha}/"
    f"log_{time.strftime('%Y%m%d-%H%M%S')}"
)
os.makedirs(save_dir, exist_ok=True)

all_rows = []
for layer in args.layers:
    layer_index = layer - 1
    print(f"training SupCon fusion head for BEATs layer {layer}")

    train_inputs = []
    train_labels = []
    machine_to_label = {machine: idx for idx, machine in enumerate(machine_names)}
    for machine in machine_names:
        ch1 = load_feature_layers(args.save_path, "beats_ft1_ch1", args.dataset_name, args.train_split, args.pooling, machine)[layer_index]
        ch2 = load_feature_layers(args.save_path, "beats_ft1_ch2", args.dataset_name, args.train_split, args.pooling, machine)[layer_index]
        train_inputs.append(make_fusion_input(ch1, ch2))
        train_labels.append(torch.full((ch1.size(0),), machine_to_label[machine], dtype=torch.long))

    train_inputs = torch.cat(train_inputs, dim=0)
    train_labels = torch.cat(train_labels, dim=0)
    mean = train_inputs.mean(dim=0, keepdim=True).to(device)
    std = train_inputs.std(dim=0, keepdim=True).clamp_min(torch.finfo(train_inputs.dtype).eps).to(device)
    train_inputs_standardized = (train_inputs - mean.cpu()) / std.cpu()
    local_positive_mask = None
    if args.positive_mode == "local_knn":
        local_positive_mask = build_local_positive_mask(
            train_inputs_standardized,
            train_labels,
            k_pos=args.positive_k,
            same_label_only=True,
        )

    model = FusionHead(
        input_dim=train_inputs.size(1),
        hidden_dim=args.hidden_dim,
        embedding_dim=args.embedding_dim,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = SupConLoss(temperature=args.temperature) if args.positive_mode == "machine" else MaskedSupConLoss(temperature=args.temperature)
    sample_indices = torch.arange(train_inputs.size(0), dtype=torch.long)
    loader = DataLoader(TensorDataset(train_inputs, train_labels, sample_indices), batch_size=args.batch_size, shuffle=True, drop_last=True)

    model.train()
    for epoch in range(1, args.epochs + 1):
        epoch_losses = []
        for x, y, sample_index in loader:
            x = (x.to(device) - mean) / std
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            emb = model(x)
            if args.positive_mode == "machine":
                loss = criterion(emb, y)
            else:
                batch_positive_mask = local_positive_mask[sample_index][:, sample_index]
                loss = criterion(emb, batch_positive_mask)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())
        print(f"layer {layer} epoch {epoch}/{args.epochs} loss {np.mean(epoch_losses):.4f}")

    for machine in machine_names:
        train_ch1_layers = load_feature_layers(args.save_path, "beats_ft1_ch1", args.dataset_name, args.train_split, args.pooling, machine)
        train_ch2_layers = load_feature_layers(args.save_path, "beats_ft1_ch2", args.dataset_name, args.train_split, args.pooling, machine)
        test_ch1_layers = load_feature_layers(args.save_path, "beats_ft1_ch1", args.dataset_name, args.eval_split, args.pooling, machine)
        test_ch2_layers = load_feature_layers(args.save_path, "beats_ft1_ch2", args.dataset_name, args.eval_split, args.pooling, machine)

        train_features = make_fusion_input(train_ch1_layers[layer_index], train_ch2_layers[layer_index])
        test_features = make_fusion_input(test_ch1_layers[layer_index], test_ch2_layers[layer_index])
        train_emb = encode_features(model, train_features, mean, std, device, args.eval_batch_size)
        test_emb = encode_features(model, test_features, mean, std, device, args.eval_batch_size)

        train_machine_mask = np.array(train_data["machine_names"]) == machine
        test_machine_mask = np.array(test_data["machine_names"]) == machine
        train_source_mask = np.array(train_data["source_list"])[train_machine_mask] == "source"
        train_source_indexes = torch.from_numpy(np.where(train_source_mask)[0])
        train_target_indexes = torch.from_numpy(np.where(~train_source_mask)[0])
        source_list_machine = np.array(test_data["source_list"])[test_machine_mask].reshape(-1) == "source"
        gt_list = np.asarray(test_data["label_list"])[test_machine_mask].reshape(-1)

        scores = knn_score(
            train_emb,
            test_emb,
            train_source_indexes,
            train_target_indexes,
            args.top_k,
            args.graph_k,
            args.graph_alpha,
        )
        scores = domain_wise_zscore(scores, source_list_machine)
        row = evaluate_variant(gt_list, source_list_machine, scores)
        row.update({"layer": layer, "machine": machine})
        all_rows.append(row)

summary = summarize(all_rows, save_dir, "supcon_fusion")
summary["scoring"] = "supcon_fusion"
summary_df = pd.DataFrame([summary])[["scoring", "auc_source", "auc_target", "pauc", "official_score"]]
summary_df.to_csv(os.path.join(save_dir, "summary.csv"), index=False)
print(summary_df)
print(f"Save log to {save_dir}")
