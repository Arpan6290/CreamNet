import os
import random
import sys

import numpy as np
import torch
import yaml
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

import csv
import logging

import matplotlib.pyplot as plt
try:
    import shap
except ImportError:
    shap = None

# NOTE: this file lives at Unified/utils.py, so its own directory *is*
# the project root — no ".." needed. The previous version went one
# level too high, which broke `from models.unified_model import ...`
# below since models/ lives inside Unified/, not above it.
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# from models.unified_model import DecoupledE3NNMultiTaskModel
from models.final_model import DecoupledE3NNMultiTaskModel


DATASET_ID_TO_NAME = {
    0: "lnqm",
    1: "tmqm",
    2: "ddec4",
}

DATASET_NAME_TO_ID = {v: k for k, v in DATASET_ID_TO_NAME.items()}

NODE_FEATURE_NAMES = {
    "lnqm": [
        "atomic_number",
        "atomic_number_squared",
        "electronegativity",
        "covalent_radius",
        "betweenness_centrality",
        "is_lanthanide",
        "oxidation_state",
        "f_occupancy",
        "j_quantum_number",
    ],
    "tmqm": [
        "atomic_number",
        "atomic_number_squared",
        "electronegativity",
        "covalent_radius",
        "betweenness_centrality",
        "is_transition_metal",
        "atomic_valence",
    ],
    "ddec4": [
        "atomic_number",
        "atomic_number_squared",
        "electronegativity",
        "covalent_radius",
        "betweenness_centrality",
    ],
    "all": [
        "atomic number",
        "atomic number squared",
        "electronegativity",
        "covalent radius",
        "betweenness centrality",
        "valence_electrons",
        "radial_density",
        "ionization_energy",
        "h_neighbor_count"
    ],
}

EDGE_FEATURE_NAMES = [
    "distance",
    "inverse distance",
    "absolute delta en",
    "sum covalentradii",
    "signed delta en",
]

LAN_NAMES = {
    57: "La", 58: "Ce", 59: "Pr", 60: "Nd", 61: "Pm",
    62: "Sm", 63: "Eu", 64: "Gd", 65: "Tb", 66: "Dy",
    67: "Ho", 68: "Er", 69: "Tm", 70: "Yb", 71: "Lu",
}
LN_NAMES = {
    57: "La", 58: "Ce", 59: "Pr", 60: "Nd", 61: "Pm",
    62: "Sm", 63: "Eu", 64: "Gd", 65: "Tb", 66: "Dy",
    67: "Ho", 68: "Er", 69: "Tm", 70: "Yb", 71: "Lu",
}
TM_NAMES = {
    21: "Sc", 22: "Ti", 23: "V", 24: "Cr", 25: "Mn",
    26: "Fe", 27: "Co", 28: "Ni", 29: "Cu", 30: "Zn",

    39: "Y", 40: "Zr", 41: "Nb", 42: "Mo", 43: "Tc",
    44: "Ru", 45: "Rh", 46: "Pd", 47: "Ag", 48: "Cd",

    72: "Hf", 73: "Ta", 74: "W", 75: "Re", 76: "Os",
    77: "Ir", 78: "Pt", 79: "Au", 80: "Hg",
    104: "Rf", 105: "Db", 106: "Sg", 107: "Bh",
    108: "Hs", 109: "Mt", 110: "Ds", 111: "Rg", 112: "Cn"
}


def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_device():
    # return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"{"cuda" if torch.cuda.is_available() else "cpu"} available and will be used"
    )
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_dataset_name(dataset):
    dataset = str(dataset).lower()
    if dataset not in NODE_FEATURE_NAMES:
        raise ValueError(
            f"Unknown dataset '{dataset}'. "
            f"Expected one of {list(NODE_FEATURE_NAMES)}."
        )
    return dataset


def get_node_feature_names(dataset, num_features=None):
    dataset = normalize_dataset_name(dataset)
    names = NODE_FEATURE_NAMES[dataset]

    if num_features is not None and num_features > len(names):
        raise ValueError(
            f"{dataset}: graph has {num_features} node features, "
            f"but only {len(names)} names are defined."
        )

    return names[:num_features] if num_features is not None else names.copy()


def get_edge_feature_names(num_features=None):
    if num_features is not None and num_features > len(EDGE_FEATURE_NAMES):
        raise ValueError(
            f"Graph has {num_features} edge features, "
            f"but only {len(EDGE_FEATURE_NAMES)} names are defined."
        )
    return (
        EDGE_FEATURE_NAMES[:num_features]
        if num_features is not None
        else EDGE_FEATURE_NAMES.copy()
    )


def get_split_path(cfg, split="test", dataset=None):
    dataset = dataset or cfg["data"]["selected_dataset"].lower()
    if dataset not in cfg["data"]["splits"]:
        raise ValueError(f"Unknown dataset: {dataset}")
    key = f"{split}_file"
    return cfg["data"]["splits"][dataset][key]


def load_dataset(cfg, split="test", dataset=None):
    path = get_split_path(cfg, split, dataset)
    data = torch.load(path, weights_only=False)
    return data


def get_loader(cfg, split="test", dataset=None, shuffle=False, batch_size=None):
    data = load_dataset(cfg, split, dataset)
    return DataLoader(
        data,
        batch_size=batch_size or cfg["training"]["batch_size"],
        shuffle=shuffle,
    )


def to_batch(data_list):
    return Batch.from_data_list(data_list)


def get_num_node_features(cfg, dataset=None):
    dataset = normalize_dataset_name(
        dataset or cfg["data"]["selected_dataset"]
    )
    return cfg["model"]["num_node_features"][dataset]


def build_model(cfg, device, dataset=None):
    model_cfg = cfg["model"]
    return DecoupledE3NNMultiTaskModel(
        num_node_features=get_num_node_features(cfg, dataset),
        num_edge_features=model_cfg["num_edge_features"],
        num_layers=model_cfg["num_layers"],
        irreps_hidden=model_cfg["irreps_hidden"],
        lmax=model_cfg["lmax"],
        add_en_vector_bias=model_cfg["add_en_vector_bias"],
        use_ln_mask=model_cfg["use_ln_mask"],
    ).to(device)


def load_checkpoint(path, device):
    checkpoint = torch.load(
        path,
        weights_only=False,
        map_location=device,
    )
    return (
        checkpoint["model_state_dict"]
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
        else checkpoint
    )


def resolve_checkpoint_path(cfg, dataset=None, checkpoint_path=None):
    if checkpoint_path:
        path = checkpoint_path
    else:
        dataset = normalize_dataset_name(
            dataset or cfg["data"]["selected_dataset"]
        )
        if dataset == "all":
            path = cfg["shap"]["checkpoint"]
        else:
            path = cfg["training"]['all'].get("save_model_path")

    if not path:
        raise ValueError(
            f"No checkpoint configured for dataset '{dataset}'."
        )
    if not os.path.isabs(path) and not os.path.exists(path):
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        candidate = os.path.join(repo_root, path)
        if os.path.exists(candidate):
            return candidate
    return path


def load_model(
    cfg,
    device,
    checkpoint_path=None,
    dataset=None,
):
    dataset = normalize_dataset_name(
        dataset or cfg["data"]["selected_dataset"]
    )

    path = resolve_checkpoint_path(
        cfg,
        dataset,
        checkpoint_path,
    )
    print(
        "Model loading from path: ",path
    )
    model = build_model(cfg, device, dataset)

    checkpoint = torch.load(
        path,
        weights_only=False,
        map_location=device,
    )

    state_dict = (
        checkpoint["model_state_dict"]
        if isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
        else checkpoint
    )

    if "mean_mask" in state_dict and "feature_mean" not in state_dict:
        state_dict["feature_mean"] = state_dict.pop("mean_mask")

    if "std_mask" in state_dict and "feature_std" not in state_dict:
        state_dict["feature_std"] = state_dict.pop("std_mask")

    model.load_state_dict(state_dict)
    model.eval()
    return model


def predict_batch(model, batch, device=None):
    if device is not None:
        batch = batch.to(device)
    model.eval()
    with torch.no_grad():
        return model(batch)


def select_output(outputs, task):
    charges, dipole, mbo = outputs
    if task == "charge":
        return charges
    if task == "dipole":
        return dipole
    if task in ("mbo", "bond", "bond_order"):
        return mbo
    raise ValueError(f"Unknown task: {task}")


def batch_model_output(model, graphs, device, task):
    batch = Batch.from_data_list(graphs).to(device)
    return select_output(predict_batch(model, batch), task)


def capture_module_input(model, module_name):
    captured = {}

    module = model
    for name in module_name.split("."):
        module = getattr(module, name)

    def hook(_, inputs, __):
        captured["input"] = inputs[0]

    handle = module.register_forward_hook(hook)
    return captured, handle


def get_lanthanide_mask(atomic_numbers):
    return (atomic_numbers >= 57) & (atomic_numbers <= 71)


def collect_lanthanide_latents(model, loader, device, module_name="charge_head"):
    latents = []
    labels = []

    captured, handle = capture_module_input(model, module_name)
    model.eval()

    try:
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device)
                model(batch)
                latent = captured["input"]
                atomic_numbers = batch.z.long()
                mask = get_lanthanide_mask(atomic_numbers)
                latents.append(latent[mask].detach().cpu())
                labels.append(atomic_numbers[mask].detach().cpu())
    finally:
        handle.remove()

    if not latents:
        return np.empty((0, 0), dtype=np.float32), np.empty(0, dtype=np.int32)

    return (
        torch.cat(latents).numpy().astype(np.float32),
        torch.cat(labels).numpy().astype(np.int32),
    )


def perturb_graph_feature(graph, feature_type, index, value):
    graph = graph.clone()

    if feature_type == "node":
        graph.x[index] = torch.as_tensor(
            value,
            dtype=graph.x.dtype,
            device=graph.x.device,
        )
    elif feature_type == "edge":
        features = torch.as_tensor(
            value,
            dtype=graph.edge_attr.dtype,
            device=graph.edge_attr.device,
        )
        graph.edge_attr[index] = features

        src, dst = graph.edge_index[:, index]
        reverse = (graph.edge_index[0] == dst) & (graph.edge_index[1] == src)
        reverse[index] = False
        reverse_indices = torch.where(reverse)[0]

        if reverse_indices.numel():
            reverse_features = features.clone()
            if reverse_features.numel() >= 5:
                reverse_features[4] = -reverse_features[4]
            graph.edge_attr[reverse_indices] = reverse_features
    else:
        raise ValueError(f"Unknown feature_type: {feature_type}")

    return graph


def predict_perturbed_graphs(model, graphs, device, task):
    return batch_model_output(model, graphs, device, task)


def extract_graph_output(output, graph_index=0, node_index=None, edge_index=None):
    if node_index is not None:
        return output[node_index]
    if edge_index is not None:
        return output[edge_index]
    return output[graph_index]


def feature_perturbation_predictor(
    features,
    model,
    graph,
    feature_type,
    target_index,
    task,
    device,
    batch_size=16,
    output_index=None,
):
    features = np.asarray(features, dtype=np.float32)
    if features.ndim == 1:
        features = features[None, :]

    outputs = []

    for start in range(0, len(features), batch_size):
        chunk = features[start:start + batch_size]
        graphs = [
            perturb_graph_feature(
                graph,
                feature_type,
                target_index,
                value,
            )
            for value in chunk
        ]

        batch = Batch.from_data_list(graphs).to(device)

        with torch.no_grad():
            prediction = select_output(model(batch), task)

        if task == "charge":
            ptr = batch.ptr.detach().cpu().numpy()
            values = prediction.detach().cpu().numpy()
            for graph_id in range(len(graphs)):
                idx = ptr[graph_id] + output_index
                outputs.append(float(values[idx].reshape(-1)[0]))

        elif task == "mbo":
            values = prediction.detach().cpu().numpy()
            num_edges = graph.edge_index.shape[1]
            for graph_id in range(len(graphs)):
                idx = graph_id * num_edges + output_index
                outputs.append(float(values[idx].reshape(-1)[0]))

        elif task == "dipole":
            values = prediction.detach().cpu().numpy()
            outputs.append(values)

        else:
            raise ValueError(f"Unknown task: {task}")

    if task == "dipole":
        return np.concatenate(outputs, axis=0)

    return np.asarray(outputs, dtype=np.float64)


def make_node_predictor(model, graph, atom_index, task, device, batch_size=16, output_index=None):
    if output_index is None:
        output_index = atom_index
    return lambda features: feature_perturbation_predictor(
        features,
        model,
        graph,
        "node",
        atom_index,
        task,
        device,
        batch_size,
        output_index,
    )


def make_edge_predictor(model, graph, edge_index, task, device, batch_size=16, output_index=None):
    if output_index is None:
        output_index = edge_index
    return lambda features: feature_perturbation_predictor(
        features,
        model,
        graph,
        "edge",
        edge_index,
        task,
        device,
        batch_size,
        output_index,
    )


def get_dataset_id(graph):
    value = graph.dataset_type

    if torch.is_tensor(value):
        return int(value.reshape(-1)[0].item())

    return int(value)


def get_dataset_name(dataset_id):
    return DATASET_ID_TO_NAME[int(dataset_id)]


def get_lanthanide_name(atomic_number):
    return LAN_NAMES.get(int(atomic_number), str(int(atomic_number)))


def is_transition_metal(z):
    z = int(z)

    return (
        21 <= z <= 30
        or 39 <= z <= 48
        or 72 <= z <= 80
        or 104 <= z <= 112
    )


def is_lanthanide(z):
    z = int(z)
    return 57 <= z <= 71


def is_target_atom(graph, atom_idx):
    dataset_id = get_dataset_id(graph)
    z = int(graph.z[atom_idx])

    if dataset_id == 0:
        return is_lanthanide(z)

    if dataset_id == 1:
        return is_transition_metal(z)

    if dataset_id == 2:
        return True

    return False


def get_target_atom_mask(graph):
    return torch.tensor(
        [
            is_target_atom(graph, i)
            for i in range(graph.num_nodes)
        ],
        dtype=torch.bool,
        device=graph.z.device,
    )


def collect_node_pool(dataset):
    features = []
    metadata = []

    for graph_idx, graph in enumerate(dataset):
        x = graph.x.detach().cpu().numpy()
        dataset_id = get_dataset_id(graph)

        for atom_idx in range(x.shape[0]):
            if not is_target_atom(graph, atom_idx):
                continue

            features.append(x[atom_idx])

            metadata.append(
                {
                    "graph_idx": graph_idx,
                    "atom_idx": atom_idx,
                    "dataset_id": dataset_id,
                    "atomic_number": int(
                        graph.z[atom_idx]
                    ),
                }
            )

    return (
        np.asarray(
            features,
            dtype=np.float32,
        ),
        metadata,
    )


def collect_edge_pool(dataset):
    features = []
    metadata = []

    for graph_idx, graph in enumerate(dataset):
        edge_attr = (
            graph.edge_attr
            .detach()
            .cpu()
            .numpy()
        )

        edge_index = (
            graph.edge_index
            .detach()
            .cpu()
        )

        dataset_id = get_dataset_id(graph)

        for edge_idx in range(edge_attr.shape[0]):
            src = int(edge_index[0, edge_idx])
            dst = int(edge_index[1, edge_idx])

            if src >= dst:
                continue

            if dataset_id in (0, 1):
                if not (
                    is_target_atom(graph, src)
                    or is_target_atom(graph, dst)
                ):
                    continue

            features.append(edge_attr[edge_idx])

            metadata.append(
                {
                    "graph_idx": graph_idx,
                    "edge_idx": edge_idx,
                    "src": src,
                    "dst": dst,
                    "dataset_id": dataset_id,
                    "src_z": int(graph.z[src]),
                    "dst_z": int(graph.z[dst]),
                }
            )

    return (
        np.asarray(
            features,
            dtype=np.float32,
        ),
        metadata,
    )


def stratified_sample(values, n, rng):
    values = np.asarray(values)

    if len(values) <= n:
        return np.arange(len(values), dtype=int)

    groups = {}

    for idx, value in enumerate(values):
        groups.setdefault(int(value), []).append(idx)

    chosen = []

    for group in groups.values():
        if len(chosen) >= n:
            break

        chosen.append(int(rng.choice(group)))

    remaining = np.setdiff1d(
        np.arange(len(values), dtype=int),
        np.asarray(chosen, dtype=int),
    )

    if len(chosen) < n and len(remaining):
        extra = rng.choice(
            remaining,
            size=min(n - len(chosen), len(remaining)),
            replace=False,
        )

        chosen.extend(extra.tolist())

    return np.asarray(chosen, dtype=int)


def build_node_background(features, metadata, n, rng):
    atomic_numbers = np.asarray(
        [item["atomic_number"] for item in metadata]
    )

    indices = stratified_sample(
        atomic_numbers,
        min(n, len(features)),
        rng,
    )

    return features[indices]


def build_edge_background(features, n, rng):
    distances = features[:, 0]

    bins = np.quantile(distances, [0.2, 0.4, 0.6, 0.8])

    strata = np.digitize(distances, bins)

    indices = stratified_sample(
        strata,
        min(n, len(features)),
        rng,
    )

    return features[indices]


def select_node_targets(metadata, n, rng):
    atomic_numbers = np.asarray(
        [item["atomic_number"] for item in metadata]
    )

    indices = stratified_sample(
        atomic_numbers,
        min(n, len(metadata)),
        rng,
    )

    return [metadata[i] for i in indices]


def select_edge_targets(metadata, features, n, rng):
    if len(metadata) == 0:
        return []

    distances = features[:, 0]

    bins = np.quantile(distances, [0.2, 0.4, 0.6, 0.8])

    strata = np.digitize(distances, bins)

    indices = stratified_sample(
        strata,
        min(n, len(metadata)),
        rng,
    )

    return [metadata[i] for i in indices]


def run_kernel_shap(predictor, background, sample, nsamples):
    explainer = shap.KernelExplainer(predictor, background)

    values = explainer.shap_values(sample, nsamples=nsamples)

    return np.asarray(values)


def summarize_shap(values, feature_names):
    values = np.asarray(values)

    mean_abs = np.mean(np.abs(values), axis=0)
    mean_signed = np.mean(values, axis=0)
    median_signed = np.median(values, axis=0)

    pct_positive = np.mean(values > 0, axis=0) * 100
    pct_negative = np.mean(values < 0, axis=0) * 100

    order = np.argsort(mean_abs)[::-1]

    return [
        (
            feature_names[i],
            mean_abs[i],
            mean_signed[i],
            median_signed[i],
            pct_positive[i],
            pct_negative[i],
        )
        for i in order
    ]


def setup_shap_logger(output_dir):
    os.makedirs(output_dir, exist_ok=True)

    logger = logging.getLogger("LANTERN_SHAP")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    file_handler = logging.FileHandler(
        os.path.join(output_dir, "shap_analysis.log"),
        mode="w",
    )
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


def count_by_dataset(metadata):
    counts = {
        "lnqm": 0,
        "tmqm": 0,
        "ddec4": 0,
    }

    for item in metadata:
        name = get_dataset_name(item["dataset_id"])

        if name in counts:
            counts[name] += 1

    return counts


def visualise_latent(data_x, labels, output_path):
    import matplotlib.pyplot as plt
    from sklearn.cluster import DBSCAN
    from sklearn.manifold import TSNE
    import umap.umap_ as umap

    os.makedirs(output_path, exist_ok=True)

    data_x = np.asarray(data_x, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int32)

    if len(data_x) < 3:
        raise ValueError("At least three latent samples are required.")

    unique_labels = sorted(np.unique(labels))
    label_names = {
        int(z): LAN_NAMES.get(int(z), str(int(z)))
        for z in unique_labels
    }

    tsne_embedding = TSNE(
        n_components=2,
        perplexity=min(30, max(2, len(data_x) - 1)),
        random_state=42,
        init="pca",
        learning_rate="auto",
    ).fit_transform(data_x)

    umap_embedding = umap.UMAP(
        n_components=2,
        n_neighbors=min(30, len(data_x) - 1),
        min_dist=0.3,
        metric="euclidean",
        random_state=42,
    ).fit_transform(data_x)

    colors = plt.cm.tab20(np.linspace(0, 1, len(unique_labels)))

    def plot_embedding(embedding, filename, title, xlabel, ylabel):
        fig, ax = plt.subplots(figsize=(10, 8))
        for z, color in zip(unique_labels, colors):
            mask = labels == z
            ax.scatter(
                embedding[mask, 0],
                embedding[mask, 1],
                s=12,
                alpha=0.75,
                color=color,
                label=label_names[int(z)],
            )
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(title="Lanthanide", bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, filename), dpi=300, bbox_inches="tight")
        plt.close()

    plot_embedding(
        tsne_embedding,
        "latent_tsne.png",
        "Lanthanide latent representation — t-SNE",
        "t-SNE 1",
        "t-SNE 2",
    )

    plot_embedding(
        umap_embedding,
        "latent_umap.png",
        "Lanthanide latent representation — UMAP",
        "UMAP 1",
        "UMAP 2",
    )

    def cluster_composition(cluster_labels, cluster_id):
        members = labels[cluster_labels == cluster_id]
        values, counts = np.unique(members, return_counts=True)
        return sorted(
            [(label_names[int(z)], int(n)) for z, n in zip(values, counts)],
            key=lambda x: -x[1],
        )

    def plot_dbscan(embedding, representation, eps, filename):
        cluster_labels = DBSCAN(eps=eps, min_samples=20).fit_predict(embedding)

        cluster_ids = sorted(c for c in np.unique(cluster_labels) if c >= 0)
        n_clusters = len(cluster_ids)
        noise_fraction = np.mean(cluster_labels == -1)

        fig, ax = plt.subplots(figsize=(11, 8))

        if n_clusters:
            cluster_colors = plt.cm.tab20(np.linspace(0, 1, max(n_clusters, 1)))
        else:
            cluster_colors = []

        for i, cluster_id in enumerate(cluster_ids):
            mask = cluster_labels == cluster_id
            composition = cluster_composition(cluster_labels, cluster_id)
            legend = f"Cluster {cluster_id + 1}: " + ", ".join(
                f"{name} ({count})" for name, count in composition
            )
            ax.scatter(
                embedding[mask, 0],
                embedding[mask, 1],
                s=14,
                alpha=0.75,
                color=cluster_colors[i],
                label=legend,
            )

        noise = cluster_labels == -1
        if noise.any():
            ax.scatter(
                embedding[noise, 0],
                embedding[noise, 1],
                s=12,
                alpha=0.5,
                marker="x",
                label=f"Noise ({noise.sum()})",
            )

        ax.set_xlabel(f"{representation.upper()} 1")
        ax.set_ylabel(f"{representation.upper()} 2")
        ax.set_title(
            f"DBSCAN on {representation.upper()}\n"
            f"eps={eps}, min_samples=20, clusters={n_clusters}, "
            f"noise={noise_fraction:.1%}"
        )
        ax.legend(
            title="DBSCAN Clusters",
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
            fontsize=9,
        )
        ax.grid(False)
        plt.tight_layout()
        plt.savefig(
            os.path.join(output_path, filename),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        for cluster_id in cluster_ids:
            composition = cluster_composition(cluster_labels, cluster_id)
            print(
                f"{representation.upper()} cluster {cluster_id + 1}: "
                + ", ".join(f"{name} ({count})" for name, count in composition)
            )

        print(f"{representation.upper()} noise: {noise_fraction:.1%}")

        return cluster_labels

    plot_dbscan(tsne_embedding, "tsne", 3.0, "dbscan_tsne.png")
    plot_dbscan(umap_embedding, "umap", 0.8, "dbscan_umap.png")