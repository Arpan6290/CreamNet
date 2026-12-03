import io
import os
import sys
import urllib.request
from pathlib import Path
import tempfile

import matplotlib

matplotlib.use("Agg")

import numpy as np
import streamlit as st
import torch
from matplotlib.figure import Figure
from rdkit import Chem
from scipy.stats import gaussian_kde


APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
for p in (PROJECT_ROOT, PROJECT_ROOT / "preprocess", PROJECT_ROOT / "models", PROJECT_ROOT / "experiments", APP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from experiments.utils import get_device, load_config, load_model, resolve_checkpoint_path
from experiments.structure_attribution import (
    create_molecule,
    draw_original_molecule,
)


from preprocess.all_dataset import MolecularHDF5Dataset
from parse_xyz import h5_to_graph
from predict import predict_graph


st.set_page_config(
    page_title="CREAM-Net",
    # page_icon="⚛",
    layout="wide",
)


def _get_model_url():
    url = os.environ.get("MODEL_URL")
    if url:
        return url
    try:
        return st.secrets.get("MODEL_URL")
    except Exception:
        return None


def _ensure_checkpoint(config_path):
    cfg = load_config(config_path)
    ckpt_path = Path(resolve_checkpoint_path(cfg))
    if not ckpt_path.is_absolute():
        ckpt_path = PROJECT_ROOT / ckpt_path

    if ckpt_path.exists():
        return str(ckpt_path)

    model_url = _get_model_url() or cfg.get("shap", {}).get("checkpoint_url")
    if not model_url:
        raise FileNotFoundError(
            f"Checkpoint not found at {ckpt_path}. "
            "Set MODEL_URL in Streamlit App Secrets (or environment) to download best.pt automatically."
        )

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_path.with_suffix(".tmp")
    with st.spinner("Downloading model weights (first run only)..."):
        urllib.request.urlretrieve(model_url, tmp_path)
        tmp_path.replace(ckpt_path)
    return str(ckpt_path)


@st.cache_resource(show_spinner="Loading CreamNet model...")
def get_cached_model(config_path):
    ckpt_path = _ensure_checkpoint(config_path)
    cfg = load_config(config_path)
    device = get_device()
    model = load_model(cfg, device, checkpoint_path=ckpt_path)
    return model, device


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------
def compute_metrics(y_true, y_pred):
    """Return RMSE, MAE and R^2 for two array-likes (flattened)."""
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)

    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))

    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    return {"RMSE": rmse, "MAE": mae, "R²": r2}


def _flat(t):
    return t.detach().cpu().numpy().reshape(-1)


# ---------------------------------------------------------------------------
# Parity plot helpers
# ---------------------------------------------------------------------------
def parity_limits(true, pred):
    values = np.concatenate([true, pred])

    low = values.min()
    high = values.max()

    margin = (high - low) * 0.05
    if margin == 0:
        margin = 0.5

    return low - margin, high + margin


def kde(values, grid):
    if len(values) < 2 or np.std(values) == 0:
        return np.zeros_like(grid)

    return gaussian_kde(values)(grid)


def plot_parity(true, pred, xlabel, ylabel, title, dpi=200):
    """
    Build a parity plot with marginal KDE densities and return it as
    PNG bytes (so it can be shown with st.image and downloaded).
    """
    true = np.asarray(true, dtype=np.float64).reshape(-1)
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)

    stats = compute_metrics(true, pred)
    low, high = parity_limits(true, pred)

    fig = Figure(figsize=(7.5, 7.5))

    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=(5, 1),
        height_ratios=(1, 5),
        left=0.12,
        right=0.93,
        bottom=0.11,
        top=0.90,
        hspace=0.025,
        wspace=0.025,
    )

    ax_top = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[1, 0])
    ax_right = fig.add_subplot(gs[1, 1])

    ax.scatter(
        true,
        pred,
        s=10,
        alpha=0.45,
        edgecolors="none",
        rasterized=True,
    )

    ax.plot([low, high], [low, high], linestyle="--", linewidth=1.2)

    ax.set_xlim(low, high)
    ax.set_ylim(low, high)

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)

    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.set_aspect("equal", adjustable="box")

    ax.text(
        0.05,
        0.95,
        f"RMSE = {stats['RMSE']:.4f}\n"
        f"MAE = {stats['MAE']:.4f}\n"
        f"$R^2$ = {stats['R²']:.4f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=12,
    )

    grid = np.linspace(low, high, 500)

    true_density = kde(true, grid)
    pred_density = kde(pred, grid)

    ax_top.plot(grid, true_density, color="blue", linewidth=1.8, zorder=3)
    ax_top.fill_between(grid, 0, true_density, color="blue", alpha=0.30, zorder=1)
    ax_top.set_xlim(low, high)
    ax_top.set_xticks([])
    ax_top.set_yticks([])
    ax_top.text(
        1.15,
        0.50,
        "True",
        transform=ax_top.transAxes,
        ha="center",
        va="center",
        fontsize=10,
    )
    for spine in ax_top.spines.values():
        spine.set_visible(False)

    ax_right.plot(pred_density, grid, color="orange", linewidth=1.8, zorder=3)
    ax_right.fill_betweenx(grid, 0, pred_density, color="orange", alpha=0.30, zorder=1)
    ax_right.set_ylim(low, high)
    ax_right.set_xticks([])
    ax_right.set_yticks([])
    ax_right.text(
        1.15,
        0.50,
        "Predicted",
        transform=ax_right.transAxes,
        rotation=90,
        ha="center",
        va="center",
        fontsize=10,
    )
    for spine in ax_right.spines.values():
        spine.set_visible(False)

    fig.suptitle(title, fontsize=16, y=0.955)

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight")
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Whole-dataset evaluation
# ---------------------------------------------------------------------------
def evaluate_dataset(h5_path, num_molecules, progress_bar=None):
    """
    Run CreamNet on every molecule in the HDF5 file, compute pooled
    RMSE / MAE / R^2, and build parity plots.

    Returns (rows, failed_count, plots) where plots maps a name to PNG bytes.
    """
    charges_t, charges_p = [], []
    dipole_t, dipole_p = [], []
    mbo_t, mbo_p = [], []
    failed = 0

    config_path = str(PROJECT_ROOT / "config2.yaml")
    model, device = get_cached_model(config_path)

    for i in range(num_molecules):
        try:
            graph, _ = h5_to_graph(
                h5_path=str(h5_path),
                index=i,
                selected_dataset="lnqm",
            )

            (
                pc,
                pd_,
                pm,
                tc,
                td,
                tm,
            ) = predict_graph(
                graph=graph,
                config_path=config_path,
                model=model,
                device=device,
            )

            charges_p.append(_flat(pc))
            charges_t.append(_flat(tc))
            dipole_p.append(_flat(pd_))
            dipole_t.append(_flat(td))

            pm_flat, tm_flat = _flat(pm), _flat(tm)
            n = min(len(pm_flat), len(tm_flat))
            mbo_p.append(pm_flat[:n])
            mbo_t.append(tm_flat[:n])

        except Exception:
            failed += 1

        if progress_bar is not None:
            progress_bar.progress(
                (i + 1) / num_molecules,
                text=f"Evaluating molecule {i + 1}/{num_molecules}",
            )

    if not charges_t:
        raise RuntimeError("No molecules could be evaluated.")

    charges_t = np.concatenate(charges_t)
    charges_p = np.concatenate(charges_p)
    dipole_t = np.concatenate(dipole_t)
    dipole_p = np.concatenate(dipole_p)
    mbo_t = np.concatenate(mbo_t)
    mbo_p = np.concatenate(mbo_p)

    # Dipole magnitude per molecule (assumes 3 components each)
    mag_t = np.linalg.norm(dipole_t.reshape(-1, 3), axis=1)
    mag_p = np.linalg.norm(dipole_p.reshape(-1, 3), axis=1)

    targets = {
        "Atomic charges": (charges_t, charges_p),
        "Dipole (components)": (dipole_t, dipole_p),
        "Dipole (|μ|)": (mag_t, mag_p),
        "Mayer bond orders": (mbo_t, mbo_p),
    }

    rows = []
    for name, (yt, yp) in targets.items():
        m = compute_metrics(yt, yp)
        rows.append(
            {
                "Property": name,
                "N values": int(len(yt)),
                "RMSE": round(m["RMSE"], 6),
                "MAE": round(m["MAE"], 6),
                "R²": round(m["R²"], 6),
            }
        )

    if progress_bar is not None:
        progress_bar.progress(1.0, text="Building parity plots...")

    plots = {
        "Atomic charge": plot_parity(
            charges_t,
            charges_p,
            "Reference atomic charge",
            "Predicted atomic charge",
            "CreamNet atomic charge",
        ),
        "Dipole magnitude": plot_parity(
            mag_t,
            mag_p,
            "Reference dipole magnitude (D)",
            "Predicted dipole magnitude (D)",
            "CreamNet dipole magnitude",
        ),
        "Mayer bond order": plot_parity(
            mbo_t,
            mbo_p,
            "Reference Mayer bond order",
            "Predicted Mayer bond order",
            "CreamNet Mayer bond order",
            #"changed a simple thing"
        ),
    }

    return rows, failed, plots


# ---------------------------------------------------------------------------
# Single-molecule display
# ---------------------------------------------------------------------------
def display_predictions(
    graph,
    predicted_charges,
    predicted_dipole,
    predicted_mbo,
    true_charges,
    true_dipole,
    true_mbo,
):
    st.subheader("Predicted Properties")

    st.markdown("#### Atomic Charges")

    atomic_numbers = graph.z.detach().cpu().tolist()

    periodic_table = Chem.GetPeriodicTable()

    charge_rows = []

    for index, (atomic_number, charge, gt_charge) in enumerate(
        zip(
            atomic_numbers,
            predicted_charges.tolist(),
            true_charges.tolist(),
        )
    ):
        charge_rows.append(
            {
                "Atom": index + 1,
                "Element": periodic_table.GetElementSymbol(int(atomic_number)),
                "Z": int(atomic_number),
                "Predicted Charge": round(float(charge), 6),
                "True Charge": round(float(gt_charge), 6),
            }
        )

    st.dataframe(
        charge_rows,
        width="stretch",
        hide_index=True,
    )

    st.markdown("#### Dipole Moment")

    if predicted_dipole.numel() == 3:
        dx, dy, dz = predicted_dipole.tolist()
        tx, ty, tz = true_dipole.tolist()

        magnitude = float(torch.linalg.norm(predicted_dipole))
        magnitude_true = float(torch.linalg.norm(true_dipole))

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Predicted μx", f"{dx:.6f}", f"True: {tx:.6f}")
        c2.metric("Predicted μy", f"{dy:.6f}", f"True: {ty:.6f}")
        c3.metric("Predicted μz", f"{dz:.6f}", f"True: {tz:.6f}")
        c4.metric("Predicted |μ|", f"{magnitude:.6f}", f"True: {magnitude_true:.6f}")

    else:
        st.write(predicted_dipole.tolist())

    st.markdown("#### Mayer Bond Orders")

    edge_index = graph.edge_index.detach().cpu()

    predicted_mbo = predicted_mbo.detach().cpu().view(-1)

    mbo_rows = []
    seen = set()

    for edge_number, (src, dst) in enumerate(edge_index.t().tolist()):
        src = int(src)
        dst = int(dst)

        key = tuple(sorted((src, dst)))

        if key in seen:
            continue

        seen.add(key)

        if edge_number >= predicted_mbo.numel():
            continue

        mbo = float(predicted_mbo[edge_number])

        mbo_rows.append(
            {
                "Atom 1": src + 1,
                "Element 1": periodic_table.GetElementSymbol(int(graph.z[src])),
                "Atom 2": dst + 1,
                "Element 2": periodic_table.GetElementSymbol(int(graph.z[dst])),
                "Predicted MBO": round(mbo, 6),
                "True MBO": round(float(true_mbo[edge_number]), 6),
            }
        )

    st.dataframe(
        mbo_rows,
        width="stretch",
        hide_index=True,
    )


def clear_results():
    keys = [
        "molecule_image",
        "prediction_results",
        "rdkit_molecule",
        "graph",
        "sample",
        "molecule_index",
        "dataset_metrics",
    ]

    for key in keys:
        st.session_state.pop(key, None)


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
st.title("CreamNet")

st.caption("Lanthanide Molecular Property Prediction")

st.write(
    "Upload an HDF5 molecular dataset "
    "to visualize a molecule and predict "
    "atomic charges, dipole moment, and "
    "Mayer bond orders."
)

uploaded_file = st.file_uploader(
    "Upload HDF5 file",
    type=["h5", "hdf5"],
)

if uploaded_file is not None:

    if st.session_state.get("uploaded_filename") != uploaded_file.name:
        clear_results()
        st.session_state["uploaded_filename"] = uploaded_file.name

    temp_dir = Path(tempfile.gettempdir())

    h5_path = temp_dir / uploaded_file.name

    with open(h5_path, "wb") as f:
        f.write(uploaded_file.getvalue())

    try:

        dataset = MolecularHDF5Dataset(path_to_hdf5=str(h5_path))

        num_molecules = len(dataset)

        st.success(f"{uploaded_file.name} uploaded successfully")

        info1, info2 = st.columns(2)

        info1.metric("Number of molecules", num_molecules)
        info2.metric("Dataset", "LnQM")

        st.divider()

        molecule_index = st.number_input(
            "Molecule index",
            min_value=0,
            max_value=num_molecules - 1,
            value=0,
            step=1,
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            visualize_clicked = st.button(
                "Visualize Molecule",
                width="stretch",
                type="secondary",
            )

        with col2:
            predict_clicked = st.button(
                "Predict Properties",
                width="stretch",
                type="primary",
            )

        with col3:
            evaluate_clicked = st.button(
                "Evaluate Whole Dataset",
                width="stretch",
                type="secondary",
            )

        if visualize_clicked:

            with st.spinner("Preparing molecule..."):

                graph, sample = h5_to_graph(
                    h5_path=str(h5_path),
                    index=int(molecule_index),
                    selected_dataset="lnqm",
                )

                mol = create_molecule(graph)

                image_bytes = draw_original_molecule(
                    mol,
                    width=850,
                    height=650,
                )

                st.session_state["molecule_image"] = image_bytes
                st.session_state["rdkit_molecule"] = mol
                st.session_state["graph"] = graph
                st.session_state["sample"] = sample
                st.session_state["molecule_index"] = int(molecule_index)

        if predict_clicked:

            with st.spinner("Running CreamNet..."):

                graph, sample = h5_to_graph(
                    h5_path=str(h5_path),
                    index=int(molecule_index),
                    selected_dataset="lnqm",
                )

                config_path = str(PROJECT_ROOT / "config2.yaml")
                model, device = get_cached_model(config_path)

                (
                    predicted_charges,
                    predicted_dipole,
                    predicted_mbo,
                    true_charges,
                    true_dipole,
                    true_mbo,
                ) = predict_graph(
                    graph=graph,
                    config_path=config_path,
                    model=model,
                    device=device,
                )

            st.session_state["prediction_results"] = (
                graph,
                predicted_charges,
                predicted_dipole,
                predicted_mbo,
                true_charges,
                true_dipole,
                true_mbo,
            )

            st.session_state["graph"] = graph
            st.session_state["sample"] = sample
            st.session_state["molecule_index"] = int(molecule_index)

            if "molecule_image" not in st.session_state:
                mol = create_molecule(graph)
                st.session_state["molecule_image"] = draw_original_molecule(
                    mol,
                    width=850,
                    height=650,
                )
                st.session_state["rdkit_molecule"] = mol

        if evaluate_clicked:

            progress = st.progress(0.0, text="Starting evaluation...")

            rows, failed, plots = evaluate_dataset(
                h5_path,
                num_molecules,
                progress_bar=progress,
            )

            progress.empty()

            st.session_state["dataset_metrics"] = (rows, failed, plots)

        if "dataset_metrics" in st.session_state:

            rows, failed, plots = st.session_state["dataset_metrics"]

            st.divider()

            st.subheader("Whole-Dataset Metrics")

            st.dataframe(
                rows,
                width="stretch",
                hide_index=True,
            )

            if failed:
                st.warning(f"{failed} molecule(s) were skipped due to errors.")

            st.subheader("Parity Plots")

            tabs = st.tabs(list(plots.keys()))

            for tab, (name, png_bytes) in zip(tabs, plots.items()):
                with tab:
                    _, center, _ = st.columns([1, 2, 1])
                    with center:
                        st.image(png_bytes, width="stretch")
                        st.download_button(
                            f"Download {name} parity plot (PNG)",
                            data=png_bytes,
                            file_name=(
                                f"parity_{name.lower().replace(' ', '_')}.png"
                            ),
                            mime="image/png",
                            key=f"download_{name}",
                        )

        if (
            "molecule_image" in st.session_state
            or "prediction_results" in st.session_state
        ):

            st.divider()

            left, right = st.columns([1, 1], gap="large")

            with left:

                st.subheader("Molecule")

                if "molecule_image" in st.session_state:
                    st.image(
                        st.session_state["molecule_image"],
                        width="stretch",
                    )

                if "graph" in st.session_state:

                    graph = st.session_state["graph"]

                    st.write(
                        f"Molecule index: "
                        f"{st.session_state.get('molecule_index', 0)}"
                    )

                    st.write(f"Atoms: {graph.num_nodes}")

                    st.write(f"Graph edges: {graph.edge_index.shape[1]}")

            with right:

                if "prediction_results" in st.session_state:

                    (
                        graph,
                        predicted_charges,
                        predicted_dipole,
                        predicted_mbo,
                        true_charges,
                        true_dipole,
                        true_mbo,
                    ) = st.session_state["prediction_results"]

                    display_predictions(
                        graph=graph,
                        predicted_charges=predicted_charges,
                        predicted_dipole=predicted_dipole,
                        predicted_mbo=predicted_mbo,
                        true_charges=true_charges,
                        true_dipole=true_dipole,
                        true_mbo=true_mbo,
                    )

                else:

                    st.info("Click 'Predict Properties' to run CreamNet.")

    except Exception as e:

        st.error("Could not process the HDF5 file.")

        st.exception(e)