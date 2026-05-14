import argparse
import os
import pickle
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import hmean
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve
from sklearn.preprocessing import LabelEncoder

from src.datasets.audio_dataset import AudioDataset
from src.datasets.prepare_dcase2026 import get_dcase2026


DCASE2026_OFFICIAL_BASELINES = {
    "data_renameEmu_MAHALA": {
        "ToyCarEmu": {"auc_source": 0.6949, "auc_target": 0.6662, "pauc": 0.5347},
        "ToyCar": {"auc_source": 0.7728, "auc_target": 0.5317, "pauc": 0.5825},
        "bearingEmu": {"auc_source": 0.6592, "auc_target": 0.6228, "pauc": 0.6042},
        "fan": {"auc_source": 0.6000, "auc_target": 0.4509, "pauc": 0.5229},
        "gearboxEmu": {"auc_source": 0.7448, "auc_target": 0.5274, "pauc": 0.5397},
        "sliderEmu": {"auc_source": 0.6636, "auc_target": 0.4918, "pauc": 0.5036},
        "valveEmu": {"auc_source": 0.5660, "auc_target": 0.5650, "pauc": 0.5020},
    },
    "data_renameEmu_MSE": {
        "ToyCarEmu": {"auc_source": 0.6962, "auc_target": 0.6120, "pauc": 0.5589},
        "ToyCar": {"auc_source": 0.7562, "auc_target": 0.3787, "pauc": 0.5403},
        "bearingEmu": {"auc_source": 0.6234, "auc_target": 0.5956, "pauc": 0.5985},
        "fan": {"auc_source": 0.6145, "auc_target": 0.4694, "pauc": 0.5333},
        "gearboxEmu": {"auc_source": 0.6823, "auc_target": 0.4978, "pauc": 0.5294},
        "sliderEmu": {"auc_source": 0.6725, "auc_target": 0.4505, "pauc": 0.5038},
        "valveEmu": {"auc_source": 0.6774, "auc_target": 0.6878, "pauc": 0.5508},
    },
}


def calc_dist_matrix(x, y):
    x = torch.flatten(x, 1).float()
    y = torch.flatten(y, 1).float()
    x_norm = (x**2).sum(dim=1, keepdim=True)
    y_norm = (y**2).sum(dim=1, keepdim=True).T
    return torch.sqrt(torch.clamp(x_norm + y_norm - 2 * x @ y.T, min=0.0))


def eval_score(gt_list, scores):
    gt_list = np.asarray(gt_list)
    roc_curve(gt_list, scores)
    img_roc_auc = roc_auc_score(gt_list, scores)
    pauc = roc_auc_score(gt_list, scores, max_fpr=0.1)
    precision, recall, _ = precision_recall_curve(gt_list, scores)
    f1_scores = (2 * precision * recall) / (precision + recall + np.finfo(float).eps)
    return img_roc_auc, pauc, f1_scores[np.argmax(f1_scores)]


def compute_global_official_score(df):
    metric_values = df[["auc_source", "auc_target", "pauc"]].to_numpy().reshape(-1)
    return hmean(metric_values)


def export_dcase2026_official_comparison(best_each_machine, save_dir, suffix=""):
    ours = best_each_machine[["machine", "auc_source", "auc_target", "pauc", "official_score"]].copy()
    overall_rows = []
    machine_rows = []

    for baseline_name, metrics in DCASE2026_OFFICIAL_BASELINES.items():
        baseline_df = pd.DataFrame(
            [{"machine": machine_name, **metric_dict} for machine_name, metric_dict in metrics.items()]
        ).sort_values("machine").reset_index(drop=True)
        baseline_official_score = compute_global_official_score(baseline_df)
        baseline_df["official_score"] = baseline_official_score

        merged = ours.merge(baseline_df, on="machine", suffixes=("_ours", "_baseline"))
        merged["baseline_name"] = baseline_name
        merged["delta_auc_source"] = merged["auc_source_ours"] - merged["auc_source_baseline"]
        merged["delta_auc_target"] = merged["auc_target_ours"] - merged["auc_target_baseline"]
        merged["delta_pauc"] = merged["pauc_ours"] - merged["pauc_baseline"]
        merged["delta_official_score"] = merged["official_score_ours"] - merged["official_score_baseline"]
        machine_rows.append(merged)

        our_official_score = compute_global_official_score(ours)
        overall_rows.append({
            "baseline_name": baseline_name,
            "our_official_score": our_official_score,
            "baseline_official_score": baseline_official_score,
            "delta_official_score": our_official_score - baseline_official_score,
            "our_auc_source_hmean": hmean(ours["auc_source"]),
            "baseline_auc_source_hmean": hmean(baseline_df["auc_source"]),
            "our_auc_target_hmean": hmean(ours["auc_target"]),
            "baseline_auc_target_hmean": hmean(baseline_df["auc_target"]),
            "our_pauc_hmean": hmean(ours["pauc"]),
            "baseline_pauc_hmean": hmean(baseline_df["pauc"]),
        })

    suffix_part = f"_{suffix}" if suffix else ""
    pd.concat(machine_rows, ignore_index=True).to_csv(
        f"{save_dir}/official_baseline_machine_comparison{suffix_part}.csv", index=False
    )
    pd.DataFrame(overall_rows).to_csv(
        f"{save_dir}/official_baseline_overall_comparison{suffix_part}.csv", index=False
    )
    print("DCASE 2026 official baseline comparison")
    print(pd.DataFrame(overall_rows))


def load_feature_layers(model_name, dataset_name, split_name, pooling_feature, machine_name, save_path):
    feature_path = os.path.join(
        f"{save_path}_{model_name}",
        f"temp_{dataset_name}_{split_name}",
        f"{split_name}_{pooling_feature}_{machine_name}.pkl",
    )
    if not os.path.exists(feature_path):
        raise FileNotFoundError(
            f"Missing cached feature file: {feature_path}. "
            f"Run run_genrep_dcase2023.py for model_name={model_name} first."
        )
    with open(feature_path, "rb") as handle:
        return pickle.load(handle)


def normalize_distance_matrix(dist, distance_norm):
    if distance_norm == "none":
        return dist
    if distance_norm == "zscore":
        return (dist - dist.mean()) / (dist.std() + torch.finfo(dist.dtype).eps)
    if distance_norm == "minmax":
        return (dist - dist.min()) / (dist.max() - dist.min() + torch.finfo(dist.dtype).eps)
    raise ValueError(f"Unsupported distance_norm: {distance_norm}")


def fuse_distances(train_layers_by_model, test_layers_by_model, layer_index, weights_by_model, distance_norm):
    fused_dist = None
    for model_name in train_layers_by_model:
        dist = calc_dist_matrix(
            test_layers_by_model[model_name][layer_index],
            train_layers_by_model[model_name][layer_index],
        )
        dist = normalize_distance_matrix(dist, distance_norm)
        weighted_dist = weights_by_model[model_name] * dist
        fused_dist = weighted_dist if fused_dist is None else fused_dist + weighted_dist
    return fused_dist


def summarize_logs(df_log, save_dir, suffix=""):
    suffix_part = f"_{suffix}" if suffix else ""
    df_test = df_log.reset_index(drop=True)
    columns = df_test.columns
    df_avg = df_test.groupby("layer")[columns[2:]].agg(hmean)
    df_avg["official_score"] = df_test.groupby("layer").apply(compute_global_official_score)
    df_avg["oc"] = df_avg["official_score"]
    print(df_avg)

    best_layer_wise = df_avg["official_score"].argmax() + 1
    machine_layer_wise = df_test[df_test["layer"] == best_layer_wise][
        ["machine", "auc", "pauc", "auc_source", "auc_target", "official_score"]
    ]
    final_best_layer_wise = pd.DataFrame(df_avg.iloc[df_avg["official_score"].argmax()]).T
    best_each_machine = df_test.loc[df_test.groupby("machine")["official_score"].idxmax()]
    final_best_score = pd.DataFrame([{
        "auc_source": hmean(best_each_machine["auc_source"]),
        "auc_target": hmean(best_each_machine["auc_target"]),
        "pauc": hmean(best_each_machine["pauc"]),
        "official_score": compute_global_official_score(best_each_machine),
    }])

    print("BEST LAYER WISE SCORE")
    print(machine_layer_wise)
    print("FINAL BEST SCORE")
    print(final_best_score)

    df_log.to_csv(f"{save_dir}/result{suffix_part}.csv", index=False)
    df_avg.to_csv(f"{save_dir}/df_avg{suffix_part}.csv", index=False)
    machine_layer_wise.to_csv(f"{save_dir}/machine_layer_wise{suffix_part}.csv", index=False)
    final_best_layer_wise.to_csv(f"{save_dir}/final_best_layer_wise{suffix_part}.csv", index=False)
    best_each_machine.to_csv(f"{save_dir}/best_each_machine{suffix_part}.csv", index=False)
    final_best_score.to_csv(f"{save_dir}/final_best_score{suffix_part}.csv", index=False)
    export_dcase2026_official_comparison(best_each_machine, save_dir, suffix=suffix)


parser = argparse.ArgumentParser()
parser.add_argument("--model_names", nargs="+", required=True, help="Cached feature models to fuse, e.g. beats_ft1 ced-tiny")
parser.add_argument("--dataset_name", type=str, default="dcase2026")
parser.add_argument("--train_split", type=str, default="train")
parser.add_argument("--eval_split", type=str, default="test")
parser.add_argument("--pooling", type=str, default="temporal", help="Pooling key used in cached feature filenames")
parser.add_argument("--save_path", type=str, default="train_features")
parser.add_argument("--top_k", type=int, default=1)
parser.add_argument("--machines", nargs="*", default=None)
parser.add_argument("--weights", nargs="*", type=float, default=None, help="Fusion weights aligned with --model_names")
parser.add_argument("--distance_norm", type=str, default="none", choices=["none", "zscore", "minmax"])
args = parser.parse_args()

if args.dataset_name != "dcase2026":
    raise ValueError("run_distance_fusion_dcase2026.py currently supports dcase2026 only.")
if args.weights is None:
    weights = np.ones(len(args.model_names), dtype=np.float64) / len(args.model_names)
elif len(args.weights) != len(args.model_names):
    raise ValueError("--weights must have the same length as --model_names.")
else:
    weights = np.asarray(args.weights, dtype=np.float64)
    if np.any(weights < 0):
        raise ValueError("--weights must be non-negative.")
    if weights.sum() <= 0:
        raise ValueError("--weights must sum to a positive value.")
    weights = weights / weights.sum()
weights_by_model = dict(zip(args.model_names, weights))

datasets = get_dcase2026(args.train_split)
train_data = datasets["train"]
test_data = datasets[args.eval_split]
train_file_attrs = np.array(train_data["file_attrs"])
train_machine_names = np.array(train_data["machine_names"])

log_condition = (
    f"distance_fusion_models{'-'.join(args.model_names)}_topk{args.top_k}_"
    f"trainsplit{args.train_split}_evalsplit{args.eval_split}_pooling{args.pooling}_"
    f"fusionweighted_{'-'.join(f'{w:.3g}' for w in weights)}_distnorm{args.distance_norm}"
)
save_dir = f"out/{args.dataset_name}_test/distance_fusion/{log_condition}/log_{time.strftime('%Y%m%d-%H%M%S')}"
os.makedirs(save_dir, exist_ok=True)

df_log = pd.DataFrame()
df_log_wo_norm = pd.DataFrame()

machine_names = np.unique(train_data["machine_names"])
if args.machines is not None:
    machine_names = np.array([machine for machine in machine_names if machine in args.machines])
if len(machine_names) == 0:
    raise ValueError(f"No machines selected. Available machines: {np.unique(train_data['machine_names'])}")
print(f"model names: {args.model_names}")
print(f"fusion weights: {weights_by_model}")
print(f"distance norm: {args.distance_norm}")
print(f"machine names: {machine_names}")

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

    train_class_ids_machine = train_file_attrs[train_machine_names == class_name]
    label_encoder = LabelEncoder()
    label_encoder.fit(train_class_ids_machine)

    train_source_mask = np.array(train_dataset.source_list) == "source"
    train_source_indexes = torch.from_numpy(np.where(train_source_mask)[0])
    train_target_indexes = torch.from_numpy(np.where(~train_source_mask)[0])
    if len(train_source_indexes) == 0 or len(train_target_indexes) == 0:
        raise ValueError(f"{class_name} requires both source and target train samples.")

    train_layers_by_model = {}
    test_layers_by_model = {}
    for model_name in args.model_names:
        train_layers_by_model[model_name] = load_feature_layers(
            model_name, args.dataset_name, args.train_split, args.pooling, class_name, args.save_path
        )
        test_layers_by_model[model_name] = load_feature_layers(
            model_name, args.dataset_name, args.eval_split, args.pooling, class_name, args.save_path
        )
        print(
            f"{model_name}: train {tuple(train_layers_by_model[model_name].shape)}, "
            f"test {tuple(test_layers_by_model[model_name].shape)}"
        )

    n_layers = min(features.shape[0] for features in train_layers_by_model.values())
    machine_list = np.array(test_data["machine_names"])
    source_list = np.array(test_data["source_list"])
    source_list_machine = source_list[machine_list == class_name].reshape(-1) == "source"
    gt_list = np.asarray(test_dataset.label_list).reshape(-1)
    gt_source = gt_list[(source_list_machine == True) | (gt_list != 0)]
    gt_target = gt_list[(source_list_machine == False) | (gt_list != 0)]

    for layer_index in range(n_layers):
        print(f" layer {layer_index + 1}")
        dist_matrix = fuse_distances(
            train_layers_by_model,
            test_layers_by_model,
            layer_index,
            weights_by_model,
            args.distance_norm,
        )
        source_dist = dist_matrix[:, train_source_indexes]
        target_dist = dist_matrix[:, train_target_indexes]

        topk_value_source, topk_index_source = torch.topk(source_dist, k=args.top_k, dim=1, largest=False)
        topk_value_target, topk_index_target = torch.topk(target_dist, k=args.top_k, dim=1, largest=False)
        topk_index_source = train_source_indexes[topk_index_source]
        topk_index_target = train_target_indexes[topk_index_target]
        topk_indexes = torch.cat([topk_index_source, topk_index_target], 1)

        value_source = torch.mean(topk_value_source, 1).cpu().detach().numpy()
        value_target = torch.mean(topk_value_target, 1).cpu().detach().numpy()

        source_std = np.std(value_source) + np.finfo(float).eps
        target_std = np.std(value_target) + np.finfo(float).eps
        standardized_source_scores = (value_source - np.mean(value_source)) / source_std
        standardized_target_scores = (value_target - np.mean(value_target)) / target_std

        scores = np.minimum(standardized_source_scores, standardized_target_scores)
        min_indices = np.argmin(np.stack((standardized_source_scores, standardized_target_scores), axis=-1), axis=-1)
        topk_indexes_w_norm = topk_indexes[np.arange(topk_indexes.shape[0]), min_indices]

        scores_wo_norm = np.minimum(value_source, value_target)
        min_indices_wo_norm = np.argmin(np.stack((value_source, value_target), axis=-1), axis=-1)
        topk_indexes_wo_norm = topk_indexes[np.arange(topk_indexes.shape[0]), min_indices_wo_norm]

        score_source = scores[(source_list_machine == True) | (gt_list != 0)]
        score_target = scores[(source_list_machine == False) | (gt_list != 0)]
        auc_all, pauc_all, f1_all = eval_score(gt_list, scores)
        auc_source, pauc_source, f1_source = eval_score(gt_source, score_source)
        auc_target, pauc_target, f1_target = eval_score(gt_target, score_target)
        official_score = hmean([auc_source, auc_target, pauc_all])

        score_source_wo_norm = scores_wo_norm[(source_list_machine == True) | (gt_list != 0)]
        score_target_wo_norm = scores_wo_norm[(source_list_machine == False) | (gt_list != 0)]
        auc_all_wo_norm, pauc_all_wo_norm, f1_all_wo_norm = eval_score(gt_list, scores_wo_norm)
        auc_source_wo_norm, pauc_source_wo_norm, f1_source_wo_norm = eval_score(gt_source, score_source_wo_norm)
        auc_target_wo_norm, pauc_target_wo_norm, f1_target_wo_norm = eval_score(gt_target, score_target_wo_norm)
        official_score_wo_norm = hmean([auc_source_wo_norm, auc_target_wo_norm, pauc_all_wo_norm])

        topk_indexes_source = topk_indexes_w_norm[source_list_machine]
        topk_indexes_target = topk_indexes_w_norm[~source_list_machine]
        acc_source = np.mean(["source" in train_dataset.file_list[int(ix)].split("/")[-1] for ix in topk_indexes_source])
        acc_target = np.mean(["target" in train_dataset.file_list[int(ix)].split("/")[-1] for ix in topk_indexes_target])

        topk_indexes_source_wo_norm = topk_indexes_wo_norm[source_list_machine]
        topk_indexes_target_wo_norm = topk_indexes_wo_norm[~source_list_machine]
        acc_source_wo_norm = np.mean(["source" in train_dataset.file_list[int(ix)].split("/")[-1] for ix in topk_indexes_source_wo_norm])
        acc_target_wo_norm = np.mean(["target" in train_dataset.file_list[int(ix)].split("/")[-1] for ix in topk_indexes_target_wo_norm])

        df_log = pd.concat([df_log, pd.DataFrame({
            "layer": [layer_index + 1],
            "machine": [class_name],
            "auc_source": [auc_source],
            "auc_target": [auc_target],
            "pauc": [pauc_all],
            "official_score": [official_score],
            "auc": [auc_all],
            "pauc_source": [pauc_source],
            "pauc_target": [pauc_target],
            "acc_source": [acc_source],
            "acc_target": [acc_target],
            "f1": [f1_all],
            "f1_source": [f1_source],
            "f1_target": [f1_target],
        })])

        df_log_wo_norm = pd.concat([df_log_wo_norm, pd.DataFrame({
            "layer": [layer_index + 1],
            "machine": [class_name],
            "auc_source": [auc_source_wo_norm],
            "auc_target": [auc_target_wo_norm],
            "pauc": [pauc_all_wo_norm],
            "official_score": [official_score_wo_norm],
            "auc": [auc_all_wo_norm],
            "pauc_source": [pauc_source_wo_norm],
            "pauc_target": [pauc_target_wo_norm],
            "acc_source": [acc_source_wo_norm],
            "acc_target": [acc_target_wo_norm],
            "f1": [f1_all_wo_norm],
            "f1_source": [f1_source_wo_norm],
            "f1_target": [f1_target_wo_norm],
        })])

        df_log.to_csv(f"{save_dir}/result.csv", index=False)
        df_log_wo_norm.to_csv(f"{save_dir}/result_wo_norm.csv", index=False)

summarize_logs(df_log, save_dir)
summarize_logs(df_log_wo_norm, save_dir, suffix="wo_norm")
print(f"Save log to {save_dir}")
print("Done")
