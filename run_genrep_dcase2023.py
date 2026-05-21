import pickle
import os
import sys
import numpy as np
import pandas as pd
import time
from tqdm import tqdm
from scipy.stats import hmean
from src.datasets.prepare_dcase2023 import get_dcase2023
from src.datasets.prepare_dcase2026 import get_dcase2026
from src.datasets.audio_dataset import AudioDataset

import torch 
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve

import argparse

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

parser = argparse.ArgumentParser()
parser.add_argument('--model_name', type=str, default="beats_ft1", help='ast or beats')
parser.add_argument('--train_pct', type=float, default=1, help='path to save results')
parser.add_argument('--pretrained_model_dir', type=str, default=".", help='path to saved models')
parser.add_argument('--dataset_name', type=str, default='dcase2026')
parser.add_argument('--eval_split', type=str, default="test", help='Include test set')
parser.add_argument('--train_split', type=str, default="train", help='train, add, or train+add')
parser.add_argument('--top_k', type=int, default=1, help='Top k')
parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
parser.add_argument('--temporal_pooling', action="store_true", default=False, help='Temporal pooling or not')
parser.add_argument('--spectral_pooling', action="store_true", default=False, help='Spectral pooling or not')
parser.add_argument('--audio_length', type=int, default=160000, help='Audio length')
parser.add_argument('--save_path', type=str, default='train_features', help='path to save results')
parser.add_argument('--n_mix_support', type=int, default=None, help='Number of support samples to mix')
parser.add_argument('--alpha', type=float, default=0.90, help='Alpha value for mixup')
parser.add_argument('--save_official', action="store_true", default=False, help='Save official submission files')
parser.add_argument('--machines', nargs='*', default=None, help='Optional machine names to run')
parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'mps', 'cuda'], help='Device to run inference on')
parser.add_argument('--ced_model_path', type=str, default=None, help='Hugging Face path or local directory for CED models')
parser.add_argument('--use_source_graph', action="store_true", default=False, help='Enhance source memory bank with one-step KNN graph smoothing')
parser.add_argument('--use_target_graph', action="store_true", default=False, help='Enhance target memory bank with one-step KNN graph smoothing')
parser.add_argument('--use_joint_graph', action="store_true", default=False, help='Enhance source and target memory banks together with one joint KNN graph')
parser.add_argument('--graph_k', type=int, default=5, help='Number of source KNN neighbors for source graph memory enhancement')
parser.add_argument('--graph_alpha', type=float, default=0.2, help='Graph smoothing strength for source memory enhancement')
parser.add_argument('--target_graph_alpha', type=float, default=None, help='Graph smoothing strength for target memory enhancement')

args = parser.parse_args()
model_name = args.model_name
pt_model_dir = args.pretrained_model_dir
if model_name.lower() == "beats_ft1":
    single_best_layer = 4
else:
    single_best_layer = 5

dataset_name = args.dataset_name
train_split = args.train_split
top_k = args.top_k
batch_size = args.batch_size
pooling_feature = None
temporal_pooling = args.temporal_pooling
spectral_pooling = args.spectral_pooling
if temporal_pooling:
    pooling_feature = "temporal"
elif spectral_pooling:
    pooling_feature = "spectral"
eval_split = args.eval_split
audio_length = args.audio_length
n_mix_support = args.n_mix_support
alpha = args.alpha
save_official = args.save_official

log_condition = f'DNASD_model_name{model_name}_topk{top_k}_trainsplit{train_split}_evalsplit{eval_split}_pooling{pooling_feature}_n_mix_support{n_mix_support}_alpha{alpha}'
if args.use_source_graph:
    log_condition += f'_sourcegraph_k{args.graph_k}_alpha{args.graph_alpha}'
if args.use_target_graph:
    target_graph_alpha = args.graph_alpha if args.target_graph_alpha is None else args.target_graph_alpha
    log_condition += f'_targetgraph_k{args.graph_k}_alpha{target_graph_alpha}'
if args.use_joint_graph:
    log_condition += f'_jointgraph_k{args.graph_k}_alpha{args.graph_alpha}'
save_dir = f"out/{dataset_name}_test/patch_diff_{model_name}/{log_condition}/log_{time.strftime('%Y%m%d-%H%M%S')}"
os.makedirs(save_dir, exist_ok=True)

if dataset_name == "dcase2026":
    datasets = get_dcase2026(train_split)
else:
    datasets = get_dcase2023(train_split)
train_data = datasets['train']
test_data = datasets[eval_split]
if len(train_data["file_list"]) == 0 or len(test_data["file_list"]) == 0:
    raise FileNotFoundError(
        f"No {dataset_name} wav files were found. Check the {dataset_name}_* paths in data_config.yaml "
        "and make sure the dataset is placed relative to this repository."
    )

train_file_attrs = np.array(train_data['file_attrs'])
train_machine_names = np.array(train_data['machine_names'])
        
# ======== model ========
print(f'model name used: {model_name}')
feature_extractor = None
if model_name.startswith("beats"):
    import torch
    from beats.BEATs import BEATs, BEATsConfig
    if model_name == "beats":
        ckpt_path = f"{pt_model_dir}/BEATs_iter3_plus_AS2M.pt" 
    elif model_name == "beats_ft1":
        ckpt_path = f"{pt_model_dir}/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt1.pt"
    elif model_name == "beats_ft2":
        ckpt_path = f"{pt_model_dir}/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt"
    elif model_name == "beats_iter3":
        ckpt_path = f"{pt_model_dir}/BEATs_iter3.pt"
    elif model_name == "beats_iter3_ft1":
        ckpt_path = f"{pt_model_dir}/BEATs_iter3_finetuned_on_AS2M_cpt1.pt"
    elif model_name == "beats_iter3_ft2":
        ckpt_path = f"{pt_model_dir}/BEATs_iter3_finetuned_on_AS2M_cpt2.pt"
    if not os.path.exists(ckpt_path) or os.path.getsize(ckpt_path) == 0:
        raise FileNotFoundError(f"BEATs checkpoint is missing or empty: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location="cpu")

    cfg = BEATsConfig(checkpoint['cfg'])
    model = BEATs(cfg)
    model.load_state_dict(checkpoint['model'])

elif model_name == "beats_tokenizer":
    import torch
    from beats.Tokenizers import TokenizersConfig, Tokenizers

    # load the pre-trained checkpoints
    checkpoint = torch.load(f'{pt_model_dir}/Tokenizer_iter3_plus_AS2M.pt', map_location="cpu")

    cfg = TokenizersConfig(checkpoint['cfg'])
    model = Tokenizers(cfg)
    model.load_state_dict(checkpoint['model'])

elif model_name.startswith("ced"):
    try:
        import transformers
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
    except ImportError as exc:
        raise ImportError(
            "CED models require transformers. Install it with: pip install -U transformers safetensors"
        ) from exc
    transformers_major = int(transformers.__version__.split(".", 1)[0])
    if transformers_major >= 5:
        raise RuntimeError(
            f"transformers {transformers.__version__} is installed, but this project uses torch {torch.__version__}. "
            "Please install a 4.x release: pip install 'transformers>=4.40,<5' safetensors"
        )

    ced_model_path = args.ced_model_path or pt_model_dir
    if ced_model_path == ".":
        ced_model_path = os.path.join("pretrained", model_name.replace("_", "-"))
    if not os.path.exists(ced_model_path) and "/" not in ced_model_path:
        raise FileNotFoundError(
            f"CED model path was not found: {ced_model_path}. "
            "Download it first, for example: hf download mispeech/ced-tiny --local-dir pretrained/ced-tiny"
        )
    print(f"CED model path used: {ced_model_path}")
    feature_extractor = AutoFeatureExtractor.from_pretrained(ced_model_path, trust_remote_code=True)
    model = AutoModelForAudioClassification.from_pretrained(ced_model_path, trust_remote_code=True)

elif model_name.startswith("m2d"):
    m2d_model_path = pt_model_dir
    if os.path.isdir(m2d_model_path):
        m2d_model_path = os.path.join(m2d_model_path, "checkpoint-30.pth")
    if not os.path.exists(m2d_model_path):
        raise FileNotFoundError(f"M2D checkpoint is missing: {m2d_model_path}")
    m2d_repo_path = os.path.join(os.getcwd(), "external", "m2d")
    if not os.path.exists(os.path.join(m2d_repo_path, "examples", "portable_m2d.py")):
        raise FileNotFoundError(
            "M2D loader was not found. Clone it with: git clone https://github.com/nttcslab/m2d.git external/m2d"
        )
    sys.path.insert(0, m2d_repo_path)
    try:
        from examples.portable_m2d import PortableM2D
    except ImportError as exc:
        raise ImportError(
            "M2D requires timm, nnAudio, and einops. Install them with: "
            "pip install timm==0.4.5 nnAudio einops torchvision==0.16.2"
        ) from exc
    print(f"M2D checkpoint used: {m2d_model_path}")
    model = PortableM2D(m2d_model_path)

else:
    raise ValueError(f"Unsupported model_name: {model_name}")

print(sum([p.numel() for p in model.parameters() if p.requires_grad]))


# ======== distance matrix ========
# original
# def calc_dist_matrix(x, y):
#     """Calculate Euclidean distance matrix with torch.tensor"""
#     n = x.size(0)
#     m = y.size(0)
#     d = x.size(1)
#     x = x.unsqueeze(1).expand(n, m, d)
#     y = y.unsqueeze(0).expand(n, m, d)
#     dist_matrix = torch.sqrt(torch.pow(x - y, 2).sum(2))
#     return dist_matrix

def calc_dist_matrix(x, y):
    """Efficient Euclidean distance matrix calculation using broadcasting"""
    x_norm = (x**2).sum(dim=1, keepdim=True)  # Shape: (N, 1)
    y_norm = (y**2).sum(dim=1, keepdim=True).T  # Shape: (1, M)
    dist_matrix = torch.sqrt(torch.clamp(x_norm + y_norm - 2 * x @ y.T, min=0.0))  # Shape: (N, M)
    return dist_matrix


def build_source_graph_memory(H_s, k_graph=5, alpha=0.2, use_cosine=True):
    """Build a source-only KNN graph and apply one-step parameter-free smoothing."""
    if H_s.dim() < 2:
        raise ValueError(f"H_s must have at least 2 dimensions, got shape {tuple(H_s.shape)}")
    if not 0 <= alpha <= 1:
        raise ValueError(f"graph_alpha must be in [0, 1], got {alpha}")

    original_shape = H_s.shape
    H_s_flat = torch.flatten(H_s, 1)
    num_nodes = H_s_flat.size(0)
    if num_nodes == 0:
        raise ValueError("H_s must contain at least one source node.")
    if num_nodes == 1 or k_graph <= 0:
        return H_s.clone(), torch.eye(num_nodes, device=H_s.device, dtype=H_s.dtype)

    k_graph = min(k_graph, num_nodes - 1)
    if use_cosine:
        graph_features = torch.nn.functional.normalize(H_s_flat, p=2, dim=1)
        similarity = graph_features @ graph_features.T
    else:
        similarity = -calc_dist_matrix(H_s_flat, H_s_flat)

    similarity = similarity.clone()
    similarity.fill_diagonal_(-torch.inf)
    knn_indexes = torch.topk(similarity, k=k_graph, dim=1, largest=True).indices

    adjacency = torch.zeros(num_nodes, num_nodes, device=H_s.device, dtype=H_s.dtype)
    adjacency.scatter_(1, knn_indexes, 1.0)
    adjacency = ((adjacency + adjacency.T) > 0).to(dtype=H_s.dtype)
    adjacency = adjacency + torch.eye(num_nodes, device=H_s.device, dtype=H_s.dtype)

    degree = adjacency.sum(dim=1).clamp_min(torch.finfo(H_s.dtype).eps)
    degree_inv_sqrt = degree.pow(-0.5)
    A_norm = degree_inv_sqrt[:, None] * adjacency * degree_inv_sqrt[None, :]

    H_s_graph_flat = (1 - alpha) * H_s_flat + alpha * (A_norm @ H_s_flat)
    return H_s_graph_flat.reshape(original_shape), A_norm


def build_fully_connected_graph_memory(H, alpha=0.2):
    """Apply one-step smoothing on a fully-connected graph with self-loops."""
    if H.dim() < 2:
        raise ValueError(f"H must have at least 2 dimensions, got shape {tuple(H.shape)}")
    if not 0 <= alpha <= 1:
        raise ValueError(f"target_graph_alpha must be in [0, 1], got {alpha}")

    original_shape = H.shape
    H_flat = torch.flatten(H, 1)
    num_nodes = H_flat.size(0)
    if num_nodes == 0:
        raise ValueError("H must contain at least one node.")
    if num_nodes == 1:
        return H.clone(), torch.eye(num_nodes, device=H.device, dtype=H.dtype)

    adjacency = torch.ones(num_nodes, num_nodes, device=H.device, dtype=H.dtype)
    degree = adjacency.sum(dim=1).clamp_min(torch.finfo(H.dtype).eps)
    degree_inv_sqrt = degree.pow(-0.5)
    A_norm = degree_inv_sqrt[:, None] * adjacency * degree_inv_sqrt[None, :]

    H_graph_flat = (1 - alpha) * H_flat + alpha * (A_norm @ H_flat)
    return H_graph_flat.reshape(original_shape), A_norm


def build_joint_graph_memory(H_s, H_t, k_graph=5, alpha=0.2):
    """Build one KNN graph over source+target memory, then split smoothed banks."""
    H_s_flat = torch.flatten(H_s, 1)
    H_t_flat = torch.flatten(H_t, 1)
    source_size = H_s_flat.size(0)
    H_all = torch.cat([H_s_flat, H_t_flat], dim=0)
    H_all_graph, A_norm = build_source_graph_memory(
        H_all,
        k_graph=k_graph,
        alpha=alpha,
        use_cosine=True,
    )
    return H_all_graph[:source_size], H_all_graph[source_size:], A_norm

# ======== evaluation function ========
def eval_score(gt_list, scores):
    gt_list = np.asarray(gt_list)
    fpr, tpr, _ = roc_curve(gt_list, scores)
    img_roc_auc = roc_auc_score(gt_list, scores)
    pauc = roc_auc_score(gt_list, scores, max_fpr=0.1)
    precision, recall, thresholds = precision_recall_curve(gt_list, scores)
    f1_scores = (2 * precision * recall) / (precision + recall + np.finfo(float).eps)
    idx = np.argmax(f1_scores)
    return img_roc_auc, pauc, f1_scores[idx]


def compute_global_official_score(df):
    metric_columns = ["auc_source", "auc_target", "pauc"]
    metric_values = df[metric_columns].to_numpy().reshape(-1)
    return hmean(metric_values)


def export_dcase2026_official_comparison(best_each_machine, save_dir, suffix=""):
    if dataset_name != "dcase2026":
        return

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

        overall_rows.append({
            "baseline_name": baseline_name,
            "our_official_score": compute_global_official_score(ours),
            "baseline_official_score": baseline_official_score,
            "delta_official_score": compute_global_official_score(ours) - baseline_official_score,
            "our_auc_source_hmean": hmean(ours["auc_source"]),
            "baseline_auc_source_hmean": hmean(baseline_df["auc_source"]),
            "our_auc_target_hmean": hmean(ours["auc_target"]),
            "baseline_auc_target_hmean": hmean(baseline_df["auc_target"]),
            "our_pauc_hmean": hmean(ours["pauc"]),
            "baseline_pauc_hmean": hmean(baseline_df["pauc"]),
        })

    machine_comparison = pd.concat(machine_rows, ignore_index=True)
    overall_comparison = pd.DataFrame(overall_rows)

    print("DCASE 2026 official baseline comparison")
    print(overall_comparison)

    suffix_part = f"_{suffix}" if suffix else ""
    machine_comparison.to_csv(f"{save_dir}/official_baseline_machine_comparison{suffix_part}.csv", index=False)
    overall_comparison.to_csv(f"{save_dir}/official_baseline_overall_comparison{suffix_part}.csv", index=False)


def resolve_device(device_arg):
    mps_available = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    if device_arg == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if mps_available:
            return "mps"
        return "cpu"
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available on this machine.")
    if device_arg == "mps" and not mps_available:
        raise RuntimeError("MPS is not available on this machine.")
    return device_arg


def clear_device_cache(device_name):
    if device_name == "cuda":
        torch.cuda.empty_cache()
    elif device_name == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def strip_mps_incompatible_weight_norm(model, device_name):
    if device_name != "mps":
        return
    pos_conv = getattr(getattr(model, "encoder", None), "pos_conv", None)
    if isinstance(pos_conv, torch.nn.Sequential) and len(pos_conv) > 0:
        conv = pos_conv[0]
        try:
            torch.nn.utils.remove_weight_norm(conv, name="weight")
            print("Removed weight_norm from BEATs positional convolution for MPS compatibility.")
        except ValueError:
            pass


def is_ced_model(model_name):
    return model_name.startswith("ced")


def is_m2d_model(model_name):
    return model_name.startswith("m2d")


def pool_token_features(features, pooling_feature, model_name):
    bs = features.size(0)
    if is_m2d_model(model_name):
        if pooling_feature == "temporal":
            return features.mean(1)
        return features.mean(1)

    if is_ced_model(model_name):
        if pooling_feature == "temporal":
            freq_bins = 4
            if features.size(1) % freq_bins != 0:
                return features.mean(1)
            return features.reshape(bs, freq_bins, -1, features.size(-1)).mean(2).flatten(1)
        if pooling_feature == "spectral":
            freq_bins = 4
            if features.size(1) % freq_bins != 0:
                return features.mean(1)
            return features.reshape(bs, freq_bins, -1, features.size(-1)).mean(1).flatten(1)
        return features.mean(1)

    if pooling_feature == "temporal":
        return features.reshape(bs, 62, 8, -1).mean(1)
    if pooling_feature == "spectral":
        return features.reshape(bs, 62, 8, -1).mean(2)
    return features.mean(1)


def extract_beats_feature_layers(model, x, padding_mask, pooling_feature):
    bs = x.size(0)
    with torch.no_grad():
        _, _, attns = model.extract_features(x, padding_mask=padding_mask, need_weights=True, layer=11)
    layer_features = []
    for f_layer in attns[1:]:
        features = f_layer[0].transpose(0, 1)
        layer_features.append(pool_token_features(features, pooling_feature, model_name).cpu().unsqueeze(0))
    return torch.cat(layer_features, 0)


def extract_ced_feature_layers(model, feature_extractor, x, device, pooling_feature):
    captured_layers = []
    hooks = []

    def capture_layer(_, __, output):
        captured_layers.append(output.detach())

    for block in model.encoder.blocks:
        hooks.append(block.register_forward_hook(capture_layer))

    try:
        with torch.no_grad():
            inputs = feature_extractor(x.detach().cpu(), sampling_rate=16000, return_tensors="pt")
            inputs = {key: value.to(device) for key, value in inputs.items()}
            model(**inputs)
    finally:
        for hook in hooks:
            hook.remove()

    if not captured_layers:
        raise RuntimeError("CED feature extraction did not capture any transformer layer outputs.")

    layer_features = [
        pool_token_features(layer_output, pooling_feature, model_name).cpu().unsqueeze(0)
        for layer_output in captured_layers
    ]
    return torch.cat(layer_features, 0)


def extract_m2d_feature_layers(model, x, device, pooling_feature):
    with torch.no_grad():
        features = model(x.to(device))
    pooled = pool_token_features(features, pooling_feature, model_name)
    return pooled.cpu().unsqueeze(0)


def extract_feature_layers(model, feature_extractor, model_name, x, device, pooling_feature):
    if is_m2d_model(model_name):
        return extract_m2d_feature_layers(model, x, device, pooling_feature)
    if is_ced_model(model_name):
        return extract_ced_feature_layers(model, feature_extractor, x, device, pooling_feature)

    x = x.to(device)
    padding_mask = torch.zeros(x.shape, device=device).bool()
    return extract_beats_feature_layers(model, x, padding_mask, pooling_feature)


device = resolve_device(args.device)
print(f"device used: {device}")
strip_mps_incompatible_weight_norm(model, device)
model.to(device)
model.eval()

df_log = pd.DataFrame()
df_log_wo_norm = pd.DataFrame()

from sklearn.preprocessing import LabelEncoder

# ======= Evaluation =======
machine_names = np.unique(train_data["machine_names"])
if args.machines is not None:
    machine_names = np.array([machine for machine in machine_names if machine in args.machines])
if len(machine_names) == 0:
    raise ValueError(f"No machines selected. Available machines: {np.unique(train_data['machine_names'])}")
print(f'machine names: {machine_names}')

for class_name in machine_names:

    train_dataset = AudioDataset(
        file_list=train_data["file_list"], 
        label_list=train_data["label_list"], 
        machine_list=train_data["machine_names"], 
        source_list=train_data["source_list"],
        machine_name=class_name,
        audio_length=audio_length,
    )
    test_dataset = AudioDataset(
        file_list=test_data["file_list"], 
        label_list=test_data["label_list"], 
        machine_list=test_data["machine_names"],
        source_list=test_data["source_list"],
        machine_name=class_name,
        audio_length=audio_length,
    )
    train_class_ids_machine = train_file_attrs[train_machine_names == class_name]
    all_attrs = np.concatenate([train_class_ids_machine]) 
    label_encoder = LabelEncoder()
    label_encoder.fit(all_attrs)
    train_class_ids = label_encoder.transform(train_class_ids_machine)
    train_source_mask = np.array(train_dataset.source_list) == "source"
    train_source_indexes = torch.from_numpy(np.where(train_source_mask)[0])
    train_target_indexes = torch.from_numpy(np.where(~train_source_mask)[0])
    if len(train_source_indexes) == 0 or len(train_target_indexes) == 0:
        raise ValueError(f"{class_name} requires both source and target train samples.")

    class_tensor = torch.from_numpy(train_class_ids)
    unique_class_tensor = torch.unique(class_tensor)
    # print(f'unique class tensor: {unique_class_tensor}')

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, pin_memory=False)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, pin_memory=False)
    print(f'class name: {class_name}')

    # extract train set features
    print(f'len train dataset: {len(train_dataset)}')
    train_feature_layers = []
    train_all_lasts = []
    
    # save the embeddings if None
    save_path = args.save_path + f'_{model_name}'
    save_dir_path = f"temp_{dataset_name}_{train_split}"
    os.makedirs(os.path.join(save_path, save_dir_path), exist_ok=True)
    train_feature_filepath = os.path.join(save_path, save_dir_path, f'train_{pooling_feature}_%s.pkl' % class_name)
    if not os.path.exists(train_feature_filepath):
        for batch in tqdm(train_dataloader, '| feature extraction | train | %s |' % class_name):
            x = batch['input']
            train_feature_layers.append(
                extract_feature_layers(model, feature_extractor, model_name, x, device, pooling_feature)
            )
            
        clear_device_cache(device)
        train_feature_layers = torch.cat(train_feature_layers, 1).flatten(2)
        print(f"train_all_lasts.size(): {train_feature_layers.size()}")
        # save extracted feature
        print(f'save train set feature to: {train_feature_filepath}')
        with open(train_feature_filepath, 'wb') as f:
            pickle.dump(train_feature_layers, f)
    else:
        print('load train set feature from: %s' % train_feature_filepath)
        with open(train_feature_filepath, 'rb') as f:
            train_feature_layers = pickle.load(f)
        print(f"train_all_lasts.size(): {train_feature_layers.size()}")

    gt_list = []
    test_outputs = []
    test_feature_layers = []
    test_all_lasts = []

    save_dir_path = f"temp_{dataset_name}_{eval_split}"
    os.makedirs(os.path.join(save_path, save_dir_path), exist_ok=True)
    test_feature_filepath = os.path.join(save_path, save_dir_path, f'{eval_split}_{pooling_feature}_%s.pkl' % class_name)

    if not os.path.exists(test_feature_filepath):
        # extract test set features
        for batch in tqdm(test_dataloader, '| feature extraction | test | %s |' % class_name):
            x = batch['input']
            y = batch['label']
            gt_list.extend(y.cpu().detach().numpy())
            test_feature_layers.append(
                extract_feature_layers(model, feature_extractor, model_name, x, device, pooling_feature)
            )
            
        clear_device_cache(device)

        test_feature_layers = torch.cat(test_feature_layers, 1).flatten(2)
        print(f"test_all_lasts.size(): {test_feature_layers.size()}")
        # save extracted feature
        print(f'save test set feature to: {test_feature_filepath}')
        with open(test_feature_filepath, 'wb') as f:
            pickle.dump(test_feature_layers, f)
    else:
        print('load test set feature from: %s' % test_feature_filepath)
        with open(test_feature_filepath, 'rb') as f:
            test_feature_layers = pickle.load(f)
        print(f"train_all_lasts.size(): {test_feature_layers.size()}")
        # get ground truth
        for batch in test_dataloader:
            y = batch['label']
            gt_list.extend(y.cpu().detach().numpy())

    root_path = "./"
    if dataset_name == "dcase2023" and eval_split == 'test':
        gt_list = np.array(pd.read_csv(root_path + 'dcase2023_task2_evaluator/ground_truth_data/ground_truth_' + class_name + '_section_00_test.csv', header=None).iloc[:, 1] == 1)
        source_list_machine = np.array(pd.read_csv(root_path + 'dcase2023_task2_evaluator/ground_truth_domain/ground_truth_' + class_name + '_section_00_test.csv', header=None).iloc[:, 1] == 0)
    else:
        machine_list = np.array(test_data['machine_names'])
        source_list = np.array(test_data['source_list'])
        source_list_machine = source_list[machine_list == class_name].reshape(-1)
        source_list_machine = np.array(source_list_machine == 'source')
        gt_list = np.asarray(gt_list).reshape(-1)

    gt_source = gt_list[(source_list_machine == True) | (gt_list != 0)]
    gt_target = gt_list[(source_list_machine == False) | (gt_list != 0)]
    results_an = pd.DataFrame()
    results_an['output1'] = [f.split('/')[-1] for f in test_dataset.file_list]
    results_dec = pd.DataFrame()
    results_dec['output1'] = [f.split('/')[-1] for f in test_dataset.file_list]
    best_score = 0
    best_layer = None
    for num_layer, (train_all_lasts, test_all_lasts) in enumerate(zip(train_feature_layers, test_feature_layers)):
        print(f' layer {num_layer+1}')

        augmented_target_samples = []
        source_memory_indexes = train_source_indexes
        target_memory_indexes = train_target_indexes
        if n_mix_support is not None:
            source_train_features = train_all_lasts[train_source_indexes]
            target_train_features = train_all_lasts[train_target_indexes]
            n_mix = min(n_mix_support, source_train_features.size(0))
            original_train_size = train_all_lasts.size(0)

            # Compute distance matrix between target and source features
            ST_dist_matrix = calc_dist_matrix(
                torch.flatten(target_train_features, 1),
                torch.flatten(source_train_features, 1)
            )

            # Get top-k nearest source features for each target feature
            topk_values, topk_indexes = torch.topk(ST_dist_matrix, k=n_mix, dim=1, largest=False)

            # Perform mixup augmentation
            for i, topk_index in enumerate(topk_indexes):
                nearest_sources = source_train_features[topk_index]
                mixed_samples = alpha * target_train_features[i] + (1 - alpha) * nearest_sources
                augmented_target_samples.append(mixed_samples)

            # Stack augmented samples and update training features
            augmented_target_samples = torch.cat(augmented_target_samples, dim=0)
            print(f"augmented_target_samples: {augmented_target_samples.size()}")

            train_all_lasts = torch.cat([train_all_lasts, augmented_target_samples], dim=0)
            augmented_indexes = torch.arange(original_train_size, train_all_lasts.size(0))
            target_memory_indexes = torch.cat([target_memory_indexes, augmented_indexes], dim=0)

        test_features = torch.flatten(test_all_lasts, 1)
        source_memory_bank = torch.flatten(train_all_lasts[source_memory_indexes], 1)
        target_memory_bank = torch.flatten(train_all_lasts[target_memory_indexes], 1)
        if args.use_joint_graph:
            source_memory_bank, target_memory_bank, joint_A_norm = build_joint_graph_memory(
                source_memory_bank,
                target_memory_bank,
                k_graph=args.graph_k,
                alpha=args.graph_alpha,
            )
            print(
                f"joint source-target graph memory enabled: H_s_graph={tuple(source_memory_bank.shape)}, "
                f"H_t_graph={tuple(target_memory_bank.shape)}, A_norm={tuple(joint_A_norm.shape)}, "
                f"k={args.graph_k}, alpha={args.graph_alpha}"
            )
        elif args.use_source_graph:
            source_memory_bank, source_A_norm = build_source_graph_memory(
                source_memory_bank,
                k_graph=args.graph_k,
                alpha=args.graph_alpha,
                use_cosine=True,
            )
            print(
                f"source graph memory enabled: H_s_graph={tuple(source_memory_bank.shape)}, "
                f"A_norm={tuple(source_A_norm.shape)}, k={args.graph_k}, alpha={args.graph_alpha}"
            )
        if args.use_target_graph:
            target_alpha = args.graph_alpha if args.target_graph_alpha is None else args.target_graph_alpha
            target_memory_bank, target_A_norm = build_source_graph_memory(
                target_memory_bank,
                k_graph=args.graph_k,
                alpha=target_alpha,
                use_cosine=True,
            )
            print(
                f"target KNN graph memory enabled: H_t_graph={tuple(target_memory_bank.shape)}, "
                f"A_norm={tuple(target_A_norm.shape)}, k={args.graph_k}, alpha={target_alpha}"
            )

        # create source and target memory banks.
        source_dist = calc_dist_matrix(test_features, source_memory_bank)
        target_dist = calc_dist_matrix(test_features, target_memory_bank)
        print(f"source_dist.size(): {source_dist.size()}")
        print(f"target_dist.size(): {target_dist.size()}")

        # implement soft scoring
        topk_value_source, topk_index_source = torch.topk(source_dist, k=top_k, dim=1, largest=False)
        topk_value_target, topk_index_target = torch.topk(target_dist, k=top_k, dim=1, largest=False)
        topk_index_source = source_memory_indexes[topk_index_source]
        topk_index_target = target_memory_indexes[topk_index_target]

        topk_indexes = torch.cat([topk_index_source, topk_index_target], 1)
        value_source = torch.mean(topk_value_source, 1).cpu().detach().numpy()
        value_target = torch.mean(topk_value_target, 1).cpu().detach().numpy()

        # Standardize source and target scores
        source_mean = np.mean(value_source)
        source_std = np.std(value_source)
        standardized_source_scores = (value_source - source_mean) / source_std
        target_mean = np.mean(value_target)
        target_std = np.std(value_target)
        standardized_target_scores = (value_target - target_mean) / target_std

        # with norm
        # pick wheter the score from source or target
        scores = np.minimum(standardized_source_scores, standardized_target_scores)
        min_indices = np.argmin(np.stack((standardized_source_scores, standardized_target_scores), axis=-1), axis=-1)
        topk_indexes_w_norm = topk_indexes[np.arange(topk_indexes.shape[0]), min_indices] # since now topk_indexes are concatenated, we need to find the correct index

        # without norm
        scores_wo_norm = np.minimum(value_source, value_target)
        min_indices_wo_norm = np.argmin(np.stack((value_source, value_target), axis=-1), axis=-1)
        topk_indexes_wo_norm = topk_indexes[np.arange(topk_indexes.shape[0]), min_indices_wo_norm]

        # with norm
        # by including anomalous sample of different domain, we pick the same threshold
        score_source = scores[(source_list_machine == True) | (gt_list != 0)]
        score_target = scores[(source_list_machine == False) | (gt_list != 0)]

        auc_all, pauc_all, f1_all = eval_score(gt_list, scores)
        auc_source, pauc_source, f1_source = eval_score(gt_source, score_source)
        auc_target, pauc_target, f1_target = eval_score(gt_target, score_target)

        official_score = hmean([auc_source, auc_target, pauc_all])

        # without norm
        score_source_wo_norm = scores_wo_norm[(source_list_machine == True) | (gt_list != 0)]
        score_target_wo_norm = scores_wo_norm[(source_list_machine == False) | (gt_list != 0)]

        auc_all_wo_norm, pauc_all_wo_norm, f1_all_wo_norm = eval_score(gt_list, scores_wo_norm)
        auc_source_wo_norm, pauc_source_wo_norm, f1_source_wo_norm = eval_score(gt_source, score_source_wo_norm)
        auc_target_wo_norm, pauc_target_wo_norm, f1_target_wo_norm = eval_score(gt_target, score_target_wo_norm)

        official_score_wo_norm = hmean([auc_source_wo_norm, auc_target_wo_norm, pauc_all_wo_norm])

        print('AUC: %.4f, PAUC: %.4f, F1: %.4f' % (auc_all, pauc_all, f1_all))
        print('AUC source: %.4f, PAUC source: %.4f, F1 source: %.4f' % (auc_source, pauc_source, f1_source))
        print('AUC target: %.4f, PAUC target: %.4f, F1 target: %.4f' % (auc_target, pauc_target, f1_target))

        # ===== find the retrieval accuracy
        # with norm
        topk_indexes_source = topk_indexes_w_norm[source_list_machine]
        topk_indexes_target = topk_indexes_w_norm[~source_list_machine]
        source = 0
        
        if n_mix_support is not None:
            acc_source = 0
            acc_target = 0
            acc_source_wo_norm = 0
            acc_target_wo_norm = 0
        else:
            print(f'len topk indexes source: {len(topk_indexes_source)}')
            for id, ix in enumerate(topk_indexes_source):
                ret_name = train_dataset.file_list[ix].split('/')[-1]
                # print(ix, ret_name)
                if 'source' in ret_name:
                    source+=1
            acc_source = source / len(topk_indexes_source)

            target = 0
            print(f'len topk indexes target: {len(topk_indexes_target)}')
            # print(topk_indexes_target)
            for id, ix in enumerate(topk_indexes_target):
                # print(f'ix: {ix}')
                ret_name = train_dataset.file_list[ix].split('/')[-1]
                # print(ix, ret_name)
                if 'target' in ret_name:
                    target+=1
            acc_target = target / len(topk_indexes_target)
            print(f'retrieval acc source: {acc_source}, target: {acc_target}')

            # without norm
            topk_indexes_source_wo_norm = topk_indexes_wo_norm[source_list_machine]
            topk_indexes_target_wo_norm = topk_indexes_wo_norm[~source_list_machine]
            source_wo_norm = 0
            print(f'len topk indexes source: {len(topk_indexes_source_wo_norm)}')
            for id, ix in enumerate(topk_indexes_source_wo_norm):
                ret_name = train_dataset.file_list[ix].split('/')[-1]
                # print(ix, ret_name)
                if 'source' in ret_name:
                    source_wo_norm+=1
            acc_source_wo_norm = source_wo_norm / len(topk_indexes_source_wo_norm)

            target_wo_norm = 0
            print(f'len topk indexes target: {len(topk_indexes_target_wo_norm)}')
            for id, ix in enumerate(topk_indexes_target_wo_norm):
                ret_name = train_dataset.file_list[ix].split('/')[-1]
                # print(ix, ret_name)
                if 'target' in ret_name:
                    target_wo_norm+=1
            acc_target_wo_norm = target_wo_norm / len(topk_indexes_target_wo_norm)
            print(f'retrieval acc source: {acc_source_wo_norm}, target: {acc_target_wo_norm}')

        df_log = pd.concat([df_log, pd.DataFrame({
            'layer': [num_layer+1], 
            'machine': [class_name], 
            'auc_source': [auc_source],
            'auc_target': [auc_target],
            'pauc': [pauc_all], 
            'official_score': [official_score],
            'auc': [auc_all], 
            'pauc_source': [pauc_source],
            'pauc_target': [pauc_target],
            'acc_source': [acc_source],
            'acc_target': [acc_target],
            'f1': [f1_all],
            'f1_source': [f1_source],
            'f1_target': [f1_target],
            })]
        )
        df_log.to_csv(f'{save_dir}/result.csv', index=False)

        df_log_wo_norm = pd.concat([df_log_wo_norm, pd.DataFrame({
            'layer': [num_layer+1], 
            'machine': [class_name], 
            'auc_source': [auc_source_wo_norm],
            'auc_target': [auc_target_wo_norm],
            'pauc': [pauc_all_wo_norm], 
            'official_score': [official_score_wo_norm],
            'auc': [auc_all_wo_norm], 
            'pauc_source': [pauc_source_wo_norm],
            'pauc_target': [pauc_target_wo_norm],
            'acc_source': [acc_source_wo_norm],
            'acc_target': [acc_target_wo_norm],
            'f1': [f1_all_wo_norm],
            'f1_source': [f1_source_wo_norm],
            'f1_target': [f1_target_wo_norm],
            })]
        )
        df_log_wo_norm.to_csv(f'{save_dir}/result_wo_norm.csv', index=False)


        # ======== create challenge submission files ========
        # use layer 5 for anomaly detection
        if save_official and dataset_name == "dcase2023":
            sub_path_sb = f'./dcase2023_task2_evaluator/teams/submission/team_GenRep_{model_name}_pooling{pooling_feature}_n_mix_support{n_mix_support}_alpha{alpha}_single_best'
            sub_path_mb = f'./dcase2023_task2_evaluator/teams/submission/team_GenRep_{model_name}_pooling{pooling_feature}_n_mix_support{n_mix_support}_alpha{alpha}_machine_best'
            if not os.path.exists(sub_path_sb):
                os.makedirs(sub_path_sb)
            if not os.path.exists(sub_path_mb):
                os.makedirs(sub_path_mb)
            
            results_an[num_layer+1] = [str(s) for s in scores]
            # decision results
            precision, recall, thresholds = precision_recall_curve(gt_list, scores)
            f1_scores = (2 * precision * recall) / (precision + recall + np.finfo(float).eps)
            idx = np.argmax(f1_scores)
            optimal_threshold = thresholds[idx]
            # threshold = np.percentile(train_scores, q=90)
            decisions = scores > optimal_threshold
            results_dec[num_layer+1] = [str(int(s)) for s in decisions]

            if num_layer+1 == single_best_layer:
                results_an_single = pd.DataFrame()
                results_an_single['output1'] = results_an['output1']
                results_an_single[num_layer+1] = results_an[num_layer+1]
                results_dec_single = pd.DataFrame()
                results_dec_single['output1'] = results_dec['output1']
                results_dec_single[num_layer+1] = results_dec[num_layer+1]
                results_an_single.to_csv(sub_path_sb + '/anomaly_score_' + class_name + '_section_00' + '_test.csv',
                    encoding='utf-8', index=False, header=False)
                results_dec_single.to_csv(sub_path_sb + '/decision_result_' + class_name + '_section_00' + '_test.csv',
                    encoding='utf-8', index=False, header=False)
                
            if official_score > best_score:
                best_score = official_score
                best_layer = num_layer+1

    if save_official and dataset_name == "dcase2023":
        # save file
        print(f'best layer: {best_layer}')
        print(f'best score: {best_score}')
        results_an_best = pd.DataFrame()
        results_an_best['output1'] = results_an['output1']
        results_an_best[best_layer] = results_an[best_layer]
        results_dec_best = pd.DataFrame()
        results_dec_best['output1'] = results_dec['output1']
        results_dec_best[best_layer] = results_dec[best_layer]
        results_an_best.to_csv(sub_path_mb + '/anomaly_score_' + class_name + '_section_00' + '_test.csv',
            encoding='utf-8', index=False, header=False)
        results_dec_best.to_csv(sub_path_mb + '/decision_result_' + class_name + '_section_00' + '_test.csv',
            encoding='utf-8', index=False, header=False)
        # save to DCASE evaluator path
        if not os.path.exists(sub_path_mb): 
            os.makedirs(sub_path_mb)
        results_an_best.to_csv(sub_path_mb + '/anomaly_score_' + class_name + '_section_00' + '_test.csv',
            encoding='utf-8', index=False, header=False)
        results_dec_best.to_csv(sub_path_mb + '/decision_result_' + class_name + '_section_00' + '_test.csv',
            encoding='utf-8', index=False, header=False)

# ======== Summary with norm ========
df_test = df_log.reset_index(drop=True)
columns = df_test.columns
df_avg = df_test.groupby('layer')[columns[2:]].agg(hmean)
df_avg['official_score'] = df_test.groupby('layer').apply(compute_global_official_score)
df_avg['oc'] = df_avg['official_score']
print(df_avg)

print(f'BEST LAYER WISE SCORE')
best_layer_wise = df_avg['official_score'].argmax()+1 # index + 1 to get the layer
machine_layer_wise = df_test[df_test['layer'] == best_layer_wise][['machine', 'auc', 'pauc', 'auc_source', 'auc_target', 'official_score']]
print(machine_layer_wise)

print(f' All layer wise score:')
final_best_layer_wise = pd.DataFrame(df_avg.iloc[df_avg['official_score'].argmax()]).T
print(final_best_layer_wise)

print(f'BEST each machine')
best_each_machine = df_test.loc[df_test.groupby('machine')['official_score'].idxmax()]
print(best_each_machine)

print(f'FINAL BEST SCORE')
final_best_score = pd.DataFrame([{
    'auc_source': hmean(best_each_machine['auc_source']),
    'auc_target': hmean(best_each_machine['auc_target']),
    'pauc': hmean(best_each_machine['pauc']),
    'official_score': compute_global_official_score(best_each_machine),
}])
print(final_best_score)
export_dcase2026_official_comparison(best_each_machine, save_dir)

df_log.to_csv(f'{save_dir}/result.csv', index=False)
df_avg.to_csv(f'{save_dir}/df_avg.csv', index=False)
machine_layer_wise.to_csv(f'{save_dir}/machine_layer_wise.csv', index=False)
final_best_layer_wise.to_csv(f'{save_dir}/final_best_layer_wise.csv', index=False)
best_each_machine.to_csv(f'{save_dir}/best_each_machine.csv', index=False)
final_best_score.to_csv(f'{save_dir}/final_best_score.csv', index=False)

# ======== Summary without norm ========
df_test = df_log_wo_norm.reset_index(drop=True)
columns = df_test.columns
df_avg = df_test.groupby('layer')[columns[2:]].agg(hmean)
df_avg['official_score'] = df_test.groupby('layer').apply(compute_global_official_score)
df_avg['oc'] = df_avg['official_score']
print(df_avg)

print(f'BEST LAYER WISE SCORE')
best_layer_wise = df_avg['official_score'].argmax()+1 # index + 1 to get the layer
machine_layer_wise = df_test[df_test['layer'] == best_layer_wise][['machine', 'auc', 'pauc', 'auc_source', 'auc_target', 'official_score']]
print(machine_layer_wise)

print(f' All layer wise score:')
final_best_layer_wise = pd.DataFrame(df_avg.iloc[df_avg['official_score'].argmax()]).T
print(final_best_layer_wise)

print(f'BEST each machine')
best_each_machine = df_test.loc[df_test.groupby('machine')['official_score'].idxmax()]
print(best_each_machine)

print(f'FINAL BEST SCORE')
final_best_score = pd.DataFrame([{
    'auc_source': hmean(best_each_machine['auc_source']),
    'auc_target': hmean(best_each_machine['auc_target']),
    'pauc': hmean(best_each_machine['pauc']),
    'official_score': compute_global_official_score(best_each_machine),
}])
print(final_best_score)
export_dcase2026_official_comparison(best_each_machine, save_dir, suffix="wo_norm")

df_log_wo_norm.to_csv(f'{save_dir}/result_wo_norm.csv', index=False)

print(f"Save log to {save_dir}")
df_avg.to_csv(f'{save_dir}/df_avg_wo_norm.csv', index=False)
machine_layer_wise.to_csv(f'{save_dir}/machine_layer_wise_wo_norm.csv', index=False)
final_best_layer_wise.to_csv(f'{save_dir}/final_best_layer_wise_wo_norm.csv', index=False)
best_each_machine.to_csv(f'{save_dir}/best_each_machine_wo_norm.csv', index=False)
final_best_score.to_csv(f'{save_dir}/final_best_score_wo_norm.csv', index=False)

print(f"Done")
