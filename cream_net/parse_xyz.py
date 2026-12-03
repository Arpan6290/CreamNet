import sys
import io
from pathlib import Path

import numpy as np
import torch
import streamlit as st
from PIL import Image

from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "preprocess"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from preprocess.all_dataset import MolecularHDF5Dataset
from preprocess.all_preprocess_stratify import BaseGraphDataset


_DEFAULT_NUM_NODE_FEATURES = {
    "lnqm": 9,
    "tmqm": 9,
    "ddec4": 9,
    "all": 9,
}


class H5GraphDataset(BaseGraphDataset):

    def __init__(
        self,
        sample,
        selected_dataset="lnqm",
        target_dataset=None,
        target_num_node_features=None,
    ):
        from torch_geometric.data import InMemoryDataset

        InMemoryDataset.__init__(
            self,
            root=".",
            transform=None,
            pre_transform=None,
            pre_filter=None,
        )

        target_dataset = target_dataset or selected_dataset

        self.datatype = selected_dataset
        self.path = None
        self.convert_bohr = selected_dataset == "lnqm"

        if selected_dataset == "lnqm":
            self.properties = {
                "id": "uid",
                "coordinates": "coord",
                "atomic_numbers": "numbers",
                "charges": "hirshfeld_charges",
                "bond_orders": "mayer_bond_orders",
                "dipole": "dipole_vector_au",
                "total_charge": "charge",
            }

        elif selected_dataset == "tmqm":
            self.properties = {
                "id": "csd_code",
                "coordinates": "coord",
                "atomic_numbers": "numbers",
                "charges": "natural_charges_TPSSh",
                "bond_orders": "wiberg_bond_orders",
                "dipole": None,
                "total_charge": "charge",
            }

        elif selected_dataset == "ddec4":
            self.properties = {
                "id": "uid",
                "coordinates": "coord",
                "atomic_numbers": "numbers",
                "charges": "hirshfeld_charges",
                "bond_orders": "mayer_bond_orders",
                "dipole": None,
                "total_charge": "charge",
            }

        else:
            raise ValueError(
                f"Unsupported dataset: {selected_dataset}"
            )

        self.common_properties = {
            "id",
            "coordinates",
            "atomic_numbers",
            "charges",
            "bond_orders",
            "total_charge",
        }

        self.selected_dataset = target_dataset
        self.dataset = None

        self.has_dipole = bool(
            self.properties.get("dipole")
        )

        self.has_bond_orders = bool(
            self.properties.get("bond_orders")
        )

        if target_num_node_features is None:
            target_num_node_features = _DEFAULT_NUM_NODE_FEATURES.get(
                target_dataset
            )

        if target_num_node_features is None:
            raise ValueError(
                f"No target_num_node_features given and "
                f"no default known for target dataset "
                f"'{target_dataset}'."
            )

        self.target_num_node_features = int(
            target_num_node_features
        )

        graph = self._convert_to_graph(
            sample
        )

        if graph is None:
            raise RuntimeError(
                "Failed to convert HDF5 sample to graph."
            )

        if not torch.is_tensor(
            graph.dataset_type
        ):
            graph.dataset_type = torch.tensor(
                [graph.dataset_type],
                dtype=torch.long,
            )

        id_property = self.properties["id"]

        graph.id = str(
            getattr(
                sample,
                id_property
            )
        )

        if hasattr(
            sample,
            "unpaired_e"
        ):
            graph.unpaired_e = torch.as_tensor(
                sample.unpaired_e,
                dtype=torch.float,
            ).reshape(-1)

        if hasattr(
            sample,
            "charge"
        ):
            graph.total_charge = torch.as_tensor(
                sample.charge,
                dtype=torch.float,
            ).reshape(-1)

        self._single_graph = graph
        self.data_list = [graph]

    def len(self):
        return 1

    def get(self, idx):
        return self._single_graph

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        return self._single_graph


def h5_to_graph(
    h5_path,
    index=0,
    selected_dataset="lnqm",
    target_dataset="all",
    target_num_node_features=None,
):
    h5_path = Path(
        h5_path
    )

    if not h5_path.exists():
        raise FileNotFoundError(
            f"HDF5 file not found: {h5_path}"
        )

    dataset = MolecularHDF5Dataset(
        path_to_hdf5=str(h5_path)
    )

    if index < 0 or index >= len(dataset):
        raise IndexError(
            f"Index {index} is out of range. "
            f"Dataset contains {len(dataset)} molecules."
        )

    sample = dataset[index]

    graph_dataset = H5GraphDataset(
        sample=sample,
        selected_dataset=selected_dataset,
        target_dataset=target_dataset,
        target_num_node_features=target_num_node_features,
    )

    graph = graph_dataset[0]
    print(graph)
    print(graph.dataset_type)
    return graph, sample


def to_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()

    if isinstance(value, np.ndarray):
        return value

    try:
        return np.asarray(value[:])
    except Exception:
        return np.asarray(value)


def get_atomic_numbers(
    sample
):
    return to_numpy(
        sample.numbers
    ).reshape(-1).astype(int)


def get_coordinates(
    sample,
    selected_dataset,
):
    coordinates = to_numpy(
        sample.coord
    ).astype(float)

    coordinates = np.squeeze(
        coordinates
    )

    if coordinates.ndim != 2:
        raise ValueError(
            f"Invalid coordinate shape: "
            f"{coordinates.shape}"
        )

    if coordinates.shape[1] != 3:
        raise ValueError(
            f"Expected coordinates with "
            f"shape (N, 3), got {coordinates.shape}"
        )

    if selected_dataset == "lnqm":
        coordinates = (
            coordinates *
            0.529177210903
        )

    return coordinates


def get_mayer_bond_orders(
    sample
):
    if not hasattr(
        sample,
        "mayer_bond_orders"
    ):
        return np.empty(
            (0, 3),
            dtype=float
        )

    values = to_numpy(
        sample.mayer_bond_orders
    ).astype(float)

    values = np.squeeze(
        values
    )

    if values.ndim != 2:
        raise ValueError(
            f"Invalid Mayer bond-order shape: "
            f"{values.shape}"
        )

    if values.shape[1] != 3:
        raise ValueError(
            f"Expected Mayer bond orders "
            f"with shape (N, 3), got {values.shape}"
        )

    return values


def create_atom_only_molecule(
    sample,
):
    atomic_numbers = get_atomic_numbers(
        sample
    )

    mol = Chem.RWMol()

    for atomic_number in atomic_numbers:
        mol.AddAtom(
            Chem.Atom(
                int(atomic_number)
            )
        )

    return mol.GetMol()


def draw_atom_only_molecule(
    sample,
    width=1200,
    height=800,
):
    atomic_numbers = get_atomic_numbers(
        sample
    )

    coordinates = get_coordinates(
        sample,
        "lnqm"
    )

    n_atoms = len(
        atomic_numbers
    )

    mol = create_atom_only_molecule(
        sample
    )

    conformer = Chem.Conformer(
        n_atoms
    )

    for i in range(n_atoms):
        conformer.SetAtomPosition(
            i,
            (
                float(coordinates[i, 0]),
                float(coordinates[i, 1]),
                float(coordinates[i, 2]),
            )
        )

    mol.AddConformer(
        conformer,
        assignId=True
    )

    rdDepictor.Compute2DCoords(
        mol
    )

    drawer = rdMolDraw2D.MolDraw2DCairo(
        int(width),
        int(height),
    )

    options = drawer.drawOptions()

    options.addAtomIndices = True

    drawer.DrawMolecule(
        mol
    )

    drawer.FinishDrawing()

    return drawer.GetDrawingText()


def display_molecule_2d(
    sample,
    selected_dataset="lnqm",
):
    png_bytes = draw_atom_only_molecule(
        sample
    )

    image = Image.open(
        io.BytesIO(png_bytes)
    )

    st.image(
        image,
        width="stretch",
    )


def show_raw_mayer_bond_orders(
    sample,
):
    bond_orders = get_mayer_bond_orders(
        sample
    )

    st.subheader(
        "Mayer Bond Orders"
    )

    st.write(
        f"Shape: {bond_orders.shape}"
    )

    if len(bond_orders) == 0:
        st.write(
            "No Mayer bond-order data."
        )
        return

    st.dataframe(
        {
            "Atom i": bond_orders[:, 0].astype(int),
            "Atom j": bond_orders[:, 1].astype(int),
            "Mayer BO": bond_orders[:, 2],
        },
        width="stretch",
    )


def print_graph_info(
    graph,
):
    st.subheader(
        "Graph Information"
    )

    if hasattr(
        graph,
        "id"
    ):
        st.write(
            f"UID: {graph.id}"
        )

    if graph.num_nodes is not None:
        st.write(
            f"Atoms: {graph.num_nodes}"
        )

    if hasattr(
        graph,
        "x"
    ) and graph.x is not None:
        st.write(
            f"Node features: "
            f"{tuple(graph.x.shape)}"
        )

    if hasattr(
        graph,
        "edge_index"
    ) and graph.edge_index is not None:
        st.write(
            f"Edge index: "
            f"{tuple(graph.edge_index.shape)}"
        )

    if hasattr(
        graph,
        "edge_attr"
    ) and graph.edge_attr is not None:
        st.write(
            f"Edge features: "
            f"{tuple(graph.edge_attr.shape)}"
        )

    if hasattr(
        graph,
        "y_bond"
    ) and graph.y_bond is not None:
        st.write(
            f"Bond target: "
            f"{tuple(graph.y_bond.shape)}"
        )


def show_h5_molecule(
    h5_path,
    index=0,
    selected_dataset="lnqm",
    target_dataset="all",
):
    graph, sample = h5_to_graph(
        h5_path=h5_path,
        index=index,
        selected_dataset=selected_dataset,
        target_dataset=target_dataset,
    )

    print_graph_info(
        graph
    )

    st.subheader(
        "Raw Mayer Bond-Order Data"
    )

    show_raw_mayer_bond_orders(
        sample
    )

    st.subheader(
        "Atoms Only"
    )

    display_molecule_2d(
        sample,
        selected_dataset
    )

    return graph, sample