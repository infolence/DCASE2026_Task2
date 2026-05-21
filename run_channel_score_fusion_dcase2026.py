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
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from beats.BEATs import BEATs, BEATsConfig
from src.datasets.prepare_dcase2026 import get_dcase2026


class StereoChannelDataset(Dataset):
    def __init__(self, file_list, label_list, machine_list, source_list, machine_name, channel, audio_length=160000):
        self.file_list = [file for file, machine in zip(file_list, machine_list) if machine == machine_name]
        self.label_list = [label for label, machine in zip(label_list, machine_list) if machine == machine_name]
        self.source_list = [source for source, machine in zip(source_list, machine_list) if machine == machine_name]
        self.channel = channel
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
        wave = wave[self.channel]
        if wave.size(0) < self.audio_length:
            wave = torch.nn.functional.pad(wave, (0, self.audio_length - wave.size(0)))
        else:
            wave = wave[:self.audio_length]
        return {"input": wave, "label": torch.tensor([self.label_list[index]]).long()}


def calc_dist_matrix(x, y):
    x = torch.flatten(x, 1).float()
    y = torch.flatten(y, 1).float()
    x_norm = (x**2).sum(dim=1, keepdim=True)
    y_norm = (y**2).sum(dim=1, keepdim=True).T
    return torch.sqrt(torch.clamp(x_norm + y_norm - 2 * x @ y.T, min=0.0))


def calc_scaled_dist_matrix(x, y):
    dist = calc_dist_matrix(x, y)
    return dist / (dist.mean() + torch.finfo(dist.dtype).eps)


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


def row_normalize(adjacency, eps=1e-12):
    row_sum = adjacency.sum(dim=1, keepdim=True)
    return adjacency / row_sum.clamp_min(eps)


def build_knn_adjacency(features, k, exclude_self=True):
    features = torch.flatten(features, 1)
    num_nodes = features.size(0)
    adjacency = torch.zeros(num_nodes, num_nodes, dtype=features.dtype, device=features.device)
    if num_nodes <= 1 or k <= 0:
        return torch.eye(num_nodes, dtype=features.dtype, device=features.device)

    k = min(k, num_nodes - 1 if exclude_self else num_nodes)
    graph_features = torch.nn.functional.normalize(features, p=2, dim=1)
    similarity = graph_features @ graph_features.T
    if exclude_self:
        similarity.fill_diagonal_(-torch.inf)
    knn_indexes = torch.topk(similarity, k=k, dim=1, largest=True).indices
    adjacency.scatter_(1, knn_indexes, 1.0)
    return adjacency


def build_cross_knn_adjacency(query_features, key_features, k):
    query_features = torch.flatten(query_features, 1)
    key_features = torch.flatten(key_features, 1)
    num_query = query_features.size(0)
    num_key = key_features.size(0)
    adjacency = torch.zeros(num_query, num_key, dtype=query_features.dtype, device=query_features.device)
    if num_query == 0 or num_key == 0 or k <= 0:
        return adjacency

    k = min(k, num_key)
    query_norm = torch.nn.functional.normalize(query_features, p=2, dim=1)
    key_norm = torch.nn.functional.normalize(key_features, p=2, dim=1)
    similarity = query_norm @ key_norm.T
    knn_indexes = torch.topk(similarity, k=k, dim=1, largest=True).indices
    adjacency.scatter_(1, knn_indexes, 1.0)
    return adjacency


def build_relation_aware_graph(H_s, H_t, k_ss=5, tt_mode="full", k_tt=5, k_ts=10):
    H_s = torch.flatten(H_s, 1)
    H_t = torch.flatten(H_t, 1)
    num_source = H_s.size(0)
    num_target = H_t.size(0)

    A_ss = build_knn_adjacency(H_s, k_ss, exclude_self=True)
    if tt_mode == "full":
        A_tt = torch.ones(num_target, num_target, dtype=H_t.dtype, device=H_t.device)
        A_tt.fill_diagonal_(0.0)
    elif tt_mode == "knn":
        A_tt = build_knn_adjacency(H_t, k_tt, exclude_self=True)
    else:
        raise ValueError(f"Unsupported tt_mode: {tt_mode}")
    if num_target <= 1 or A_tt.sum() == 0:
        A_tt = torch.eye(num_target, dtype=H_t.dtype, device=H_t.device)

    A_ts = build_cross_knn_adjacency(H_t, H_s, k_ts)
    if A_ts.sum() == 0:
        A_ts = torch.zeros(num_target, num_source, dtype=H_t.dtype, device=H_t.device)

    A_ss = row_normalize(A_ss)
    A_tt = row_normalize(A_tt)
    A_ts = row_normalize(A_ts)

    assert A_ss.shape == (num_source, num_source)
    assert A_tt.shape == (num_target, num_target)
    assert A_ts.shape == (num_target, num_source)
    return A_ss, A_tt, A_ts


def relation_aware_propagation(H_s, H_t, alpha=0.2, k_ss=5, tt_mode="full", k_tt=5, k_ts=10, w_ts=0.1):
    H_s = torch.flatten(H_s, 1)
    H_t = torch.flatten(H_t, 1)
    w_tt = 1.0 - w_ts
    A_ss, A_tt, A_ts = build_relation_aware_graph(
        H_s,
        H_t,
        k_ss=k_ss,
        tt_mode=tt_mode,
        k_tt=k_tt,
        k_ts=k_ts,
    )
    Hs_refined = (1 - alpha) * H_s + alpha * (A_ss @ H_s)
    Ht_message = w_tt * (A_tt @ H_t) + w_ts * (A_ts @ H_s)
    Ht_refined = (1 - alpha) * H_t + alpha * Ht_message

    assert Hs_refined.shape == H_s.shape
    assert Ht_refined.shape == H_t.shape
    return Hs_refined, Ht_refined


def domain_wise_zscore(scores, source_list_machine):
    scores = scores.copy()
    for mask in (source_list_machine, ~source_list_machine):
        scores[mask] = (scores[mask] - scores[mask].mean()) / (scores[mask].std() + np.finfo(float).eps)
    return scores


def eval_score(gt_list, scores):
    gt_list = np.asarray(gt_list)
    img_roc_auc = roc_auc_score(gt_list, scores)
    pauc = roc_auc_score(gt_list, scores, max_fpr=0.1)
    precision, recall, _ = precision_recall_curve(gt_list, scores)
    f1_scores = (2 * precision * recall) / (precision + recall + np.finfo(float).eps)
    return img_roc_auc, pauc, f1_scores[np.argmax(f1_scores)]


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


def compute_global_official_score(df):
    return hmean(df[["auc_source", "auc_target", "pauc"]].to_numpy().reshape(-1))


def summarize(df_log, save_dir, suffix):
    df_log.to_csv(f"{save_dir}/result_{suffix}.csv", index=False)
    best_each_machine = df_log.loc[df_log.groupby("machine")["official_score"].idxmax()]
    final_best_score = pd.DataFrame([{
        "auc_source": hmean(best_each_machine["auc_source"]),
        "auc_target": hmean(best_each_machine["auc_target"]),
        "pauc": hmean(best_each_machine["pauc"]),
        "official_score": compute_global_official_score(best_each_machine),
    }])
    best_each_machine.to_csv(f"{save_dir}/best_each_machine_{suffix}.csv", index=False)
    final_best_score.to_csv(f"{save_dir}/final_best_score_{suffix}.csv", index=False)
    return final_best_score.iloc[0].to_dict()


def resolve_device(device_arg):
    if device_arg == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    if device_arg == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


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


def load_or_extract_channel_features(model, dataset, split_name, class_name, channel, args, device):
    save_path = os.path.join(
        f"{args.save_path}_{args.model_name}_ch{channel + 1}",
        f"temp_{args.dataset_name}_{split_name}",
    )
    os.makedirs(save_path, exist_ok=True)
    feature_path = os.path.join(save_path, f"{split_name}_{args.pooling}_{class_name}.pkl")
    if os.path.exists(feature_path):
        with open(feature_path, "rb") as handle:
            return pickle.load(handle)

    dataloader = DataLoader(dataset, batch_size=args.batch_size, pin_memory=False)
    feature_layers = []
    for batch in tqdm(dataloader, f"| feature extraction | {split_name} | {class_name} | ch{channel + 1} |"):
        feature_layers.append(extract_feature_layers(model, batch["input"], device))
    feature_layers = torch.cat(feature_layers, 1).flatten(2)
    with open(feature_path, "wb") as handle:
        pickle.dump(feature_layers, handle)
    return feature_layers


def branch_scores(train_features, test_features, train_source_indexes, train_target_indexes, top_k, graph_k, graph_alpha):
    source_memory = train_features[train_source_indexes]
    target_memory = train_features[train_target_indexes]
    source_memory, target_memory = build_joint_graph_memory(source_memory, target_memory, k_graph=graph_k, alpha=graph_alpha)
    source_dist = calc_dist_matrix(test_features, source_memory)
    target_dist = calc_dist_matrix(test_features, target_memory)
    topk_source, _ = torch.topk(source_dist, k=top_k, dim=1, largest=False)
    topk_target, _ = torch.topk(target_dist, k=top_k, dim=1, largest=False)
    return np.minimum(topk_source.mean(1).cpu().numpy(), topk_target.mean(1).cpu().numpy())


def acoustic_scores(train_acoustic, test_acoustic, train_source_indexes, train_target_indexes, top_k):
    source_dist = calc_scaled_dist_matrix(test_acoustic, train_acoustic[train_source_indexes])
    target_dist = calc_scaled_dist_matrix(test_acoustic, train_acoustic[train_target_indexes])
    topk_source, _ = torch.topk(source_dist, k=top_k, dim=1, largest=False)
    topk_target, _ = torch.topk(target_dist, k=top_k, dim=1, largest=False)
    return np.minimum(topk_source.mean(1).cpu().numpy(), topk_target.mean(1).cpu().numpy())


def relation_aware_branch_scores(
    train_features,
    test_features,
    train_source_indexes,
    train_target_indexes,
    top_k,
    alpha,
    k_ss,
    tt_mode,
    k_tt,
    k_ts,
    w_ts,
):
    source_memory = train_features[train_source_indexes]
    target_memory = train_features[train_target_indexes]
    source_memory, target_memory = relation_aware_propagation(
        source_memory,
        target_memory,
        alpha=alpha,
        k_ss=k_ss,
        tt_mode=tt_mode,
        k_tt=k_tt,
        k_ts=k_ts,
        w_ts=w_ts,
    )
    source_dist = calc_dist_matrix(test_features, source_memory)
    target_dist = calc_dist_matrix(test_features, target_memory)
    topk_source, _ = torch.topk(source_dist, k=top_k, dim=1, largest=False)
    topk_target, _ = torch.topk(target_dist, k=top_k, dim=1, largest=False)
    return np.minimum(topk_source.mean(1).cpu().numpy(), topk_target.mean(1).cpu().numpy())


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
    features = [extract_acoustic_feature(filename, audio_length=audio_length) for filename in tqdm(file_list, desc="acoustic features")]
    return torch.stack(features, dim=0)


def standardize_train_test_features(train_features, test_features):
    mean = train_features.mean(dim=0, keepdim=True)
    std = train_features.std(dim=0, keepdim=True).clamp_min(torch.finfo(train_features.dtype).eps)
    return (train_features - mean) / std, (test_features - mean) / std


def load_or_extract_acoustic_features(file_list, split_name, machine_name, args):
    feature_path = os.path.join(
        "train_features_acoustic",
        f"temp_{args.dataset_name}_{split_name}",
        f"{split_name}_acoustic_{machine_name}.pkl",
    )
    os.makedirs(os.path.dirname(feature_path), exist_ok=True)
    if os.path.exists(feature_path):
        with open(feature_path, "rb") as handle:
            return pickle.load(handle)

    features = extract_acoustic_features(file_list, audio_length=args.audio_length)
    with open(feature_path, "wb") as handle:
        pickle.dump(features, handle)
    return features


parser = argparse.ArgumentParser()
parser.add_argument("--model_name", type=str, default="beats_ft1")
parser.add_argument("--pretrained_model_dir", type=str, default=".")
parser.add_argument("--dataset_name", type=str, default="dcase2026")
parser.add_argument("--train_split", type=str, default="train")
parser.add_argument("--eval_split", type=str, default="test")
parser.add_argument("--pooling", type=str, default="temporal")
parser.add_argument("--save_path", type=str, default="train_features")
parser.add_argument("--top_k", type=int, default=1)
parser.add_argument("--graph_k", type=int, default=5)
parser.add_argument("--graph_alpha", type=float, default=0.2)
parser.add_argument("--batch_size", type=int, default=8)
parser.add_argument("--audio_length", type=int, default=160000)
parser.add_argument("--device", type=str, default="auto")
parser.add_argument("--betas", nargs="*", type=float, default=[0.05, 0.1, 0.2])
parser.add_argument("--deltas", nargs="*", type=float, default=[0.05, 0.1, 0.2])
parser.add_argument("--use_acoustic_score", action="store_true", default=False)
parser.add_argument("--acoustic_betas", nargs="*", type=float, default=[0.01, 0.03, 0.05, 0.1])
parser.add_argument("--run_relation_aware_sweep", action="store_true", default=False)
parser.add_argument("--relation_alpha", type=float, default=0.2)
parser.add_argument("--k_ss", type=int, default=5)
parser.add_argument("--k_ts", type=int, default=10)
parser.add_argument("--k_tt_values", nargs="*", type=int, default=[3, 5])
parser.add_argument("--w_ts_values", nargs="*", type=float, default=[0.1, 0.2, 0.3])
parser.add_argument("--machines", nargs="*", default=None)
args = parser.parse_args()

datasets = get_dcase2026(args.train_split)
train_data = datasets["train"]
test_data = datasets[args.eval_split]
machine_names = np.unique(train_data["machine_names"])
if args.machines is not None:
    machine_names = np.array([machine for machine in machine_names if machine in args.machines])

device = resolve_device(args.device)
print(f"device used: {device}")
ckpt_path = os.path.join(args.pretrained_model_dir, "BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt1.pt")
checkpoint = torch.load(ckpt_path, map_location="cpu")
model = BEATs(BEATsConfig(checkpoint["cfg"]))
model.load_state_dict(checkpoint["model"])
strip_mps_incompatible_weight_norm(model, device)
model.to(device)
model.eval()

save_dir = (
    f"out/{args.dataset_name}_test/channel_score_fusion/"
    f"model{args.model_name}_topk{args.top_k}_jointgraph_k{args.graph_k}_alpha{args.graph_alpha}_"
    f"betas{'-'.join(map(str, args.betas))}_deltas{'-'.join(map(str, args.deltas))}/"
    f"log_{time.strftime('%Y%m%d-%H%M%S')}"
)
os.makedirs(save_dir, exist_ok=True)

logs = {
    "ch1": [],
    "ch2": [],
    "diff": [],
    "absdiff": [],
    "sum": [],
    "std": [],
    "product": [],
}
if args.use_acoustic_score:
    logs["acoustic"] = []
relation_configs = []
if args.run_relation_aware_sweep:
    for w_ts in args.w_ts_values:
        relation_configs.append({
            "scoring": f"relation_ttfull_ktt0_kts{args.k_ts}_wts{w_ts}",
            "tt_mode": "full",
            "k_tt": 0,
            "k_ts": args.k_ts,
            "w_ts": w_ts,
        })
        for k_tt in args.k_tt_values:
            relation_configs.append({
                "scoring": f"relation_ttknn_ktt{k_tt}_kts{args.k_ts}_wts{w_ts}",
                "tt_mode": "knn",
                "k_tt": k_tt,
                "k_ts": args.k_ts,
                "w_ts": w_ts,
            })
    for config in relation_configs:
        logs[config["scoring"]] = []
        for delta in args.deltas:
            logs[f"{config['scoring']}_absdiff_d{delta}"] = []
for beta in args.betas:
    for delta in args.deltas:
        for interaction_name in ("diff", "absdiff", "sum", "std", "product"):
            logs[f"fusion_{interaction_name}_b{beta}_d{delta}"] = []
        if args.use_acoustic_score:
            for acoustic_beta in args.acoustic_betas:
                logs[f"fusion_absdiff_b{beta}_d{delta}_acoustic_b{acoustic_beta}"] = []

for class_name in machine_names:
    print(f"class name: {class_name}")
    train_ch1_dataset = StereoChannelDataset(
        train_data["file_list"], train_data["label_list"], train_data["machine_names"],
        train_data["source_list"], class_name, channel=0, audio_length=args.audio_length
    )
    train_ch2_dataset = StereoChannelDataset(
        train_data["file_list"], train_data["label_list"], train_data["machine_names"],
        train_data["source_list"], class_name, channel=1, audio_length=args.audio_length
    )
    test_ch1_dataset = StereoChannelDataset(
        test_data["file_list"], test_data["label_list"], test_data["machine_names"],
        test_data["source_list"], class_name, channel=0, audio_length=args.audio_length
    )
    test_ch2_dataset = StereoChannelDataset(
        test_data["file_list"], test_data["label_list"], test_data["machine_names"],
        test_data["source_list"], class_name, channel=1, audio_length=args.audio_length
    )
    train_ch1 = load_or_extract_channel_features(model, train_ch1_dataset, args.train_split, class_name, 0, args, device)
    train_ch2 = load_or_extract_channel_features(model, train_ch2_dataset, args.train_split, class_name, 1, args, device)
    test_ch1 = load_or_extract_channel_features(model, test_ch1_dataset, args.eval_split, class_name, 0, args, device)
    test_ch2 = load_or_extract_channel_features(model, test_ch2_dataset, args.eval_split, class_name, 1, args, device)
    train_acoustic = test_acoustic = None
    if args.use_acoustic_score:
        train_acoustic = load_or_extract_acoustic_features(train_ch1_dataset.file_list, args.train_split, class_name, args)
        test_acoustic = load_or_extract_acoustic_features(test_ch1_dataset.file_list, args.eval_split, class_name, args)
        train_acoustic, test_acoustic = standardize_train_test_features(train_acoustic, test_acoustic)

    train_source_mask = np.array(train_ch1_dataset.source_list) == "source"
    train_source_indexes = torch.from_numpy(np.where(train_source_mask)[0])
    train_target_indexes = torch.from_numpy(np.where(~train_source_mask)[0])
    machine_list = np.array(test_data["machine_names"])
    source_list = np.array(test_data["source_list"])
    source_list_machine = source_list[machine_list == class_name].reshape(-1) == "source"
    gt_list = np.asarray(test_ch1_dataset.label_list).reshape(-1)

    for layer_index, (tr1, te1, tr2, te2) in enumerate(zip(train_ch1, test_ch1, train_ch2, test_ch2), start=1):
        score_ch1 = domain_wise_zscore(branch_scores(tr1, te1, train_source_indexes, train_target_indexes, args.top_k, args.graph_k, args.graph_alpha), source_list_machine)
        score_ch2 = domain_wise_zscore(branch_scores(tr2, te2, train_source_indexes, train_target_indexes, args.top_k, args.graph_k, args.graph_alpha), source_list_machine)
        score_diff = domain_wise_zscore(branch_scores(tr1 - tr2, te1 - te2, train_source_indexes, train_target_indexes, args.top_k, args.graph_k, args.graph_alpha), source_list_machine)
        score_absdiff = domain_wise_zscore(branch_scores(torch.abs(tr1 - tr2), torch.abs(te1 - te2), train_source_indexes, train_target_indexes, args.top_k, args.graph_k, args.graph_alpha), source_list_machine)
        score_sum = domain_wise_zscore(branch_scores(tr1 + tr2, te1 + te2, train_source_indexes, train_target_indexes, args.top_k, args.graph_k, args.graph_alpha), source_list_machine)
        score_std = domain_wise_zscore(
            branch_scores(
                torch.stack([tr1, tr2], dim=0).std(dim=0, unbiased=False),
                torch.stack([te1, te2], dim=0).std(dim=0, unbiased=False),
                train_source_indexes,
                train_target_indexes,
                args.top_k,
                args.graph_k,
                args.graph_alpha,
            ),
            source_list_machine,
        )
        score_product = domain_wise_zscore(branch_scores(tr1 * tr2, te1 * te2, train_source_indexes, train_target_indexes, args.top_k, args.graph_k, args.graph_alpha), source_list_machine)
        score_acoustic = None
        if args.use_acoustic_score:
            score_acoustic = domain_wise_zscore(
                acoustic_scores(train_acoustic, test_acoustic, train_source_indexes, train_target_indexes, args.top_k),
                source_list_machine,
            )

        interaction_scores = {
            "diff": score_diff,
            "absdiff": score_absdiff,
            "sum": score_sum,
            "std": score_std,
            "product": score_product,
        }
        branch_items = [
            ("ch1", score_ch1),
            ("ch2", score_ch2),
            ("diff", score_diff),
            ("absdiff", score_absdiff),
            ("sum", score_sum),
            ("std", score_std),
            ("product", score_product),
        ]
        if args.use_acoustic_score:
            branch_items.append(("acoustic", score_acoustic))
        for suffix, scores in branch_items:
            row = evaluate_variant(gt_list, source_list_machine, scores)
            row.update({"layer": layer_index, "machine": class_name})
            logs[suffix].append(row)

        if args.run_relation_aware_sweep:
            for config in relation_configs:
                relation_score = domain_wise_zscore(
                    relation_aware_branch_scores(
                        tr1,
                        te1,
                        train_source_indexes,
                        train_target_indexes,
                        args.top_k,
                        args.relation_alpha,
                        args.k_ss,
                        config["tt_mode"],
                        config["k_tt"],
                        config["k_ts"],
                        config["w_ts"],
                    ),
                    source_list_machine,
                )
                row = evaluate_variant(gt_list, source_list_machine, relation_score)
                row.update({"layer": layer_index, "machine": class_name})
                logs[config["scoring"]].append(row)
                for delta in args.deltas:
                    row = evaluate_variant(gt_list, source_list_machine, relation_score + delta * score_absdiff)
                    row.update({"layer": layer_index, "machine": class_name})
                    logs[f"{config['scoring']}_absdiff_d{delta}"].append(row)

        for beta in args.betas:
            for delta in args.deltas:
                for interaction_name, interaction_score in interaction_scores.items():
                    scores = score_ch1 + beta * score_ch2 + delta * interaction_score
                    row = evaluate_variant(gt_list, source_list_machine, scores)
                    row.update({"layer": layer_index, "machine": class_name})
                    logs[f"fusion_{interaction_name}_b{beta}_d{delta}"].append(row)
                if args.use_acoustic_score:
                    for acoustic_beta in args.acoustic_betas:
                        scores = score_ch1 + beta * score_ch2 + delta * score_absdiff + acoustic_beta * score_acoustic
                        row = evaluate_variant(gt_list, source_list_machine, scores)
                        row.update({"layer": layer_index, "machine": class_name})
                        logs[f"fusion_absdiff_b{beta}_d{delta}_acoustic_b{acoustic_beta}"].append(row)

summary_rows = []
for suffix, rows in logs.items():
    final = summarize(pd.DataFrame(rows), save_dir, suffix)
    final["scoring"] = suffix
    summary_rows.append(final)

summary = pd.DataFrame(summary_rows)[["scoring", "auc_source", "auc_target", "pauc", "official_score"]]
summary = summary.sort_values("official_score", ascending=False)
summary.to_csv(f"{save_dir}/summary.csv", index=False)
if args.run_relation_aware_sweep:
    relation_rows = []
    baseline_official = summary.loc[summary["scoring"] == "ch1", "official_score"].iloc[0]
    for config in relation_configs:
        row = summary.loc[summary["scoring"] == config["scoring"]].iloc[0].to_dict()
        row.update({
            "tt_mode": config["tt_mode"],
            "k_tt": config["k_tt"],
            "k_ts": config["k_ts"],
            "w_tt": 1.0 - config["w_ts"],
            "w_ts": config["w_ts"],
            "alpha": args.relation_alpha,
            "k_ss": args.k_ss,
            "delta_official": row["official_score"] - baseline_official,
        })
        relation_rows.append(row)
    relation_df = pd.DataFrame(relation_rows)[[
        "scoring",
        "tt_mode",
        "k_tt",
        "k_ts",
        "w_tt",
        "w_ts",
        "alpha",
        "k_ss",
        "auc_source",
        "auc_target",
        "pauc",
        "official_score",
        "delta_official",
    ]].sort_values("official_score", ascending=False)
    relation_df.to_csv(f"{save_dir}/relation_aware_graph_results.csv", index=False)
    print(relation_df)
    relation_absdiff_rows = []
    for config in relation_configs:
        for delta in args.deltas:
            scoring = f"{config['scoring']}_absdiff_d{delta}"
            row = summary.loc[summary["scoring"] == scoring].iloc[0].to_dict()
            row.update({
                "base_scoring": config["scoring"],
                "tt_mode": config["tt_mode"],
                "k_tt": config["k_tt"],
                "k_ts": config["k_ts"],
                "w_tt": 1.0 - config["w_ts"],
                "w_ts": config["w_ts"],
                "alpha": args.relation_alpha,
                "k_ss": args.k_ss,
                "absdiff_delta": delta,
                "delta_official": row["official_score"] - baseline_official,
            })
            relation_absdiff_rows.append(row)
    relation_absdiff_df = pd.DataFrame(relation_absdiff_rows)[[
        "scoring",
        "base_scoring",
        "tt_mode",
        "k_tt",
        "k_ts",
        "w_tt",
        "w_ts",
        "alpha",
        "k_ss",
        "absdiff_delta",
        "auc_source",
        "auc_target",
        "pauc",
        "official_score",
        "delta_official",
    ]].sort_values("official_score", ascending=False)
    relation_absdiff_df.to_csv(f"{save_dir}/relation_aware_absdiff_results.csv", index=False)
    print(relation_absdiff_df)
print(summary)
print(f"Save log to {save_dir}")
