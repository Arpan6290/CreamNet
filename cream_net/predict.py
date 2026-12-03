import sys
from pathlib import Path
import argparse

import torch
from torch_geometric.data import Batch

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
for p in (PROJECT_ROOT, PROJECT_ROOT / "models", PROJECT_ROOT / "preprocess", PROJECT_ROOT / "experiments", APP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


from experiments.utils import (
    load_config,
    load_model,
    get_device,
)

from parse_xyz import h5_to_graph


def predict_graph(
    graph,
    config_path,
    model=None,
    device=None,
    checkpoint_path=None,
):
    if device is None:
        device = get_device()

    if model is None:
        cfg = load_config(config_path)
        model = load_model(
            cfg,
            device,
            checkpoint_path=checkpoint_path,
        )

    graph_batch = Batch.from_data_list(
        [graph]
    ).to(device)

    model.eval()

    with torch.no_grad():
        (
            predicted_charges,
            predicted_dipole,
            predicted_mbo,
        ) = model(graph_batch)

    predicted_charges = (
        predicted_charges
        .detach()
        .cpu()
        .view(-1)
    )
    true_charges = (
        graph_batch.y_charge
        .detach()
        .cpu()
        .view(-1)
    )

    predicted_dipole = (
        predicted_dipole
        .detach()
        .cpu()
        .view(-1)
    )
    true_dipole = (
        graph_batch.y_dipole
        .detach()
        .cpu()
        .view(-1)
    )

    predicted_mbo = (
        predicted_mbo
        .detach()
        .cpu()
        .view(-1)
    )
    true_mbo = (
        graph_batch.y_bond
        .detach()
        .cpu()
        .view(-1)
    )

    return (
        predicted_charges,
        predicted_dipole,
        predicted_mbo,
        true_charges,
        true_dipole,
        true_mbo
    )


def predict(
    h5_path,
    index,
    config_path,
    selected_dataset="lnqm",
):
    graph, sample = h5_to_graph(
        h5_path=h5_path,
        index=index,
        selected_dataset=selected_dataset,
    )

    (
        predicted_charges,
        predicted_dipole,
        predicted_mbo,
    ) = predict_graph(
        graph=graph,
        config_path=config_path,
    )

    return (
        graph,
        sample,
        predicted_charges,
        predicted_dipole,
        predicted_mbo,
    )


def print_predictions(
    graph,
    predicted_charges,
    predicted_dipole,
    predicted_mbo,
):
    print()
    print("=" * 60)
    print("LANTERN PREDICTIONS")
    print("=" * 60)

    print()
    print("Atomic Charges")

    for i, (
        z,
        charge,
    ) in enumerate(
        zip(
            graph.z.tolist(),
            predicted_charges.tolist(),
        )
    ):
        print(
            f"Atom {i + 1:3d} "
            f"Z={int(z):3d} "
            f"Charge={charge:+.6f}"
        )

    print()
    print(
        "Charge sum: "
        f"{predicted_charges.sum().item():+.8f}"
    )

    print()
    print("Dipole Moment")

    if predicted_dipole.numel() == 3:
        dx, dy, dz = (
            predicted_dipole.tolist()
        )

        magnitude = torch.linalg.norm(
            predicted_dipole
        ).item()

        print(f"μx = {dx:+.6f}")
        print(f"μy = {dy:+.6f}")
        print(f"μz = {dz:+.6f}")
        print(f"|μ| = {magnitude:.6f}")

    print()
    print("Mayer Bond Orders")

    edge_index = (
        graph.edge_index
        .detach()
        .cpu()
    )

    predicted_mbo = (
        predicted_mbo
        .detach()
        .cpu()
        .view(-1)
    )

    seen = set()

    for edge_number, (
        src,
        dst,
    ) in enumerate(
        edge_index.t().tolist()
    ):
        src = int(src)
        dst = int(dst)

        key = tuple(
            sorted(
                (src, dst)
            )
        )

        if key in seen:
            continue

        seen.add(key)

        if (
            edge_number
            >= predicted_mbo.numel()
        ):
            continue

        print(
            f"{src + 1:3d} - "
            f"{dst + 1:3d} : "
            f"{predicted_mbo[edge_number].item():.6f}"
        )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "h5",
        type=str,
    )

    parser.add_argument(
        "--index",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default="lnqm",
        choices=[
            "lnqm",
            "tmqm",
            "ddec4",
        ],
    )

    parser.add_argument(
        "--config",
        type=str,
        default=str(
            PROJECT_ROOT / "config2.yaml"
        ),
    )

    args = parser.parse_args()

    print(
        f"Device: {get_device()}"
    )

    print(
        f"HDF5: {args.h5}"
    )

    print(
        f"Index: {args.index}"
    )

    (
        graph,
        sample,
        predicted_charges,
        predicted_dipole,
        predicted_mbo,
    ) = predict(
        h5_path=args.h5,
        index=args.index,
        config_path=args.config,
        selected_dataset=args.dataset,
    )

    print_predictions(
        graph=graph,
        predicted_charges=predicted_charges,
        predicted_dipole=predicted_dipole,
        predicted_mbo=predicted_mbo,
    )


if __name__ == "__main__":
    main()