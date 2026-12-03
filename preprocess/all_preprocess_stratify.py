import argparse
import warnings
from tqdm import tqdm
from collections import defaultdict, Counter
import random
from pathlib import Path

import numpy as np
import torch
from torch_geometric.nn import radius_graph
from torch_geometric.data import Data, InMemoryDataset
from torch.utils.data import ConcatDataset
import yaml
import networkx as nx
from atomic_lookup import TM_ELEMENTS, ELECTRONEGATIVITY_CACHE, ATOMIC_RADIUS_CACHE, OS_LOOKUP, J_LOOKUP, IONIZATION_ENERGY_CACHE
try:
    from all_dataset import MolecularHDF5Dataset
except Exception as e:
    raise ImportError(
        'Could not import MolecularHDF5Dataset from all_dataset.py. '
        'Ensure all_dataset.py is available.'
    ) from e


BOHR_TO_ANGSTROM = 0.529177210903
LANTHANIDE_ELEMENTS = set(range(57, 72))

def normalize_ionization_energy_cache(cache):
    # cache_val = np.array(list(cache.values()), dtype=np.float32)
    # cache_val = cache_val/np.sum(cache_val)

    # cache_norm = dict(
    #     zip(
    #         cache.keys(),
    #         cache_val.tolist()
    #     )
    # )
    return cache_norm

# IONIZATION_ENERGY_CACHE = normalize_ionization_energy_cache(IONIZATION_ENERGY_CACHE)
import pandas as pd
_PUBCHEM_CSV = Path(__file__).resolve().parent.parent / "data" / "PubChemElements_all.csv"
ion_df = pd.read_csv(_PUBCHEM_CSV)
IONIZATION_ENERGY_CACHE = dict(zip(ion_df['AtomicNumber'], ion_df['IonizationEnergy']))

def get_j_quantum_number(atom_z, unpaired):
    try:
        return J_LOOKUP[atom_z, unpaired]
    except KeyError:
        warnings.warn(
            f'Unexpected configuration for J: Z={atom_z}, '
            f'unpaired={unpaired}. Defaulting to 0.0.'
        )
        return 0.0


def get_oxidation_state(atom_z, unpaired):
    try:
        return OS_LOOKUP[atom_z, unpaired]
    except KeyError:
        warnings.warn(
            f'Unexpected configuration: Z={atom_z} with '
            f'{unpaired} unpaired e-. Defaulting OS to 3.'
        )
        return 3


def compute_betweenness_centrality(edge_index, num_nodes):
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    edges = edge_index.t().tolist()
    G.add_edges_from(edges)
    centrality_dict = nx.betweenness_centrality(G)
    centrality_vals = [centrality_dict[i] for i in range(num_nodes)]
    return torch.tensor(
        centrality_vals,
        dtype=torch.float32
    ).reshape(-1, 1)


def get_element_properties(z):
    DEFAULT_ELECTRONEGATIVITY = 1.5
    DEFAULT_COVALENT_RADIUS = 1.5

    z = int(np.asarray(z).item())

    if z in ELECTRONEGATIVITY_CACHE and z in ATOMIC_RADIUS_CACHE:
        return (
            ELECTRONEGATIVITY_CACHE[z],
            ATOMIC_RADIUS_CACHE[z]
        )

    try:
        from mendeleev import element

        print(
            f'⚠️ Uncommon element Z={z} encountered. '
            f'Querying mendeleev dynamically...'
        )

        el = element(z)

        if el.en_pauling is not None:
            en = float(el.en_pauling)
        else:
            en = DEFAULT_ELECTRONEGATIVITY
            print(
                f'⚠️ Missing electronegativity for Z={z}. '
                f'Using default {en}.'
            )

        if el.covalent_radius is not None:
            rad = float(el.covalent_radius) / 100.0
        else:
            rad = DEFAULT_COVALENT_RADIUS
            print(
                f'⚠️ Missing covalent radius for Z={z}. '
                f'Using default {rad} Å.'
            )

        ELECTRONEGATIVITY_CACHE[z] = en
        ATOMIC_RADIUS_CACHE[z] = rad

        return en, rad

    except ImportError:
        print(
            f'❌ Mendeleev not installed. '
            f'Using defaults for Z={z}.'
        )
        return (
            DEFAULT_ELECTRONEGATIVITY,
            DEFAULT_COVALENT_RADIUS
        )


def count_distribution(subset):
    counter = Counter()

    for graph in subset:
        label = getattr(
            graph,
            'stratify_label',
            'Unknown'
        )
        counter[label] += 1

    total = len(subset)

    if total == 0:
        return {}

    return {
        label: {
            'count': count,
            'percentage': f'{100 * count / total:.1f}%'
        }
        for label, count in sorted(counter.items())
    }


def validate_graph(data, index=None, verbose=False):
    prefix = (
        f'Graph {index}'
        if index is not None
        else 'Graph'
    )

    errors = []

    if not hasattr(data, 'x'):
        errors.append('missing x')
        N = None
    else:
        if data.x.ndim != 2:
            errors.append(
                f'x has shape {tuple(data.x.shape)}, '
                f'expected (N,F)'
            )

        if data.x.ndim == 2:
            N = data.x.shape[0]

            if data.x.shape[1] < 1:
                errors.append(
                    'x must contain at least one node feature'
                )
        else:
            N = None

    if not hasattr(data, 'pos'):
        errors.append('missing pos')
    else:
        if data.pos.ndim != 2 or data.pos.shape[1] != 3:
            errors.append(
                f'pos has shape {tuple(data.pos.shape)}, '
                f'expected (N,3)'
            )

        if N is not None and data.pos.shape[0] != N:
            errors.append(
                f'pos has {data.pos.shape[0]} nodes, '
                f'expected {N}'
            )

    if not hasattr(data, 'z'):
        errors.append('missing z')
    else:
        if data.z.ndim != 1:
            errors.append(
                f'z has shape {tuple(data.z.shape)}, '
                f'expected (N,)'
            )

        if N is not None and data.z.shape[0] != N:
            errors.append(
                f'z has {data.z.shape[0]} atoms, '
                f'expected {N}'
            )

    E = None

    if not hasattr(data, 'edge_index'):
        errors.append('missing edge_index')

    elif data.edge_index.ndim != 2:
        errors.append(
            f'edge_index has ndim={data.edge_index.ndim}, '
            f'expected 2'
        )

    elif data.edge_index.shape[0] != 2:
        errors.append(
            f'edge_index has shape {tuple(data.edge_index.shape)}, '
            f'expected (2,E)'
        )

    else:
        E = data.edge_index.shape[1]

    if not hasattr(data, 'edge_attr'):
        errors.append('missing edge_attr')
    else:
        if data.edge_attr.ndim != 2:
            errors.append(
                f'edge_attr has shape {tuple(data.edge_attr.shape)}, '
                f'expected (E,5)'
            )
        elif data.edge_attr.shape[1] != 5:
            errors.append(
                f'edge_attr has shape {tuple(data.edge_attr.shape)}, '
                f'expected second dimension 5'
            )

        if E is not None and data.edge_attr.shape[0] != E:
            errors.append(
                f'edge_attr has {data.edge_attr.shape[0]} edges, '
                f'expected {E}'
            )

    if not hasattr(data, 'y_charge'):
        errors.append('missing y_charge')
    else:
        if data.y_charge.ndim != 2:
            errors.append(
                f'y_charge has shape {tuple(data.y_charge.shape)}, '
                f'expected (N,1)'
            )
        elif data.y_charge.shape[1] != 1:
            errors.append(
                f'y_charge has shape {tuple(data.y_charge.shape)}, '
                f'expected second dimension 1'
            )

        if N is not None and data.y_charge.shape[0] != N:
            errors.append(
                f'y_charge has {data.y_charge.shape[0]} values, '
                f'expected {N}'
            )

    if not hasattr(data, 'y_bond'):
        errors.append('missing y_bond')
    else:
        if data.y_bond.ndim != 2:
            errors.append(
                f'y_bond has shape {tuple(data.y_bond.shape)}, '
                f'expected (E,1)'
            )
        elif data.y_bond.shape[1] != 1:
            errors.append(
                f'y_bond has shape {tuple(data.y_bond.shape)}, '
                f'expected second dimension 1'
            )

        if E is not None and data.y_bond.shape[0] != E:
            errors.append(
                f'y_bond has {data.y_bond.shape[0]} values, '
                f'expected {E}'
            )

    if not hasattr(data, 'total_charge'):
        errors.append('missing total_charge')
    elif tuple(data.total_charge.shape) != (1,):
        errors.append(
            f'total_charge has {tuple(data.total_charge.shape)}, '
            f'expected (1,)'
        )

    if hasattr(data, 'y_dipole'):
        if tuple(data.y_dipole.shape) != (3,):
            errors.append(
                f'y_dipole has shape {tuple(data.y_dipole.shape)}, '
                f'expected (3,)'
            )

    if errors:
        if verbose:
            print(
                f'\n❌ {prefix} FAILED VALIDATION'
            )

            for error in errors:
                print(f'   - {error}')

        return False

    return True


class BaseGraphDataset(InMemoryDataset):

    def __init__(
        self,
        dataset,
        selected_dataset,
        common_properties,
        target_num_node_features,
        transform=None,
        pre_transform=None,
        max_samples=None
    ):
        super().__init__('.', transform, pre_transform)

        self.datatype = dataset['datatype']
        self.path = dataset['path']
        self.convert_bohr = dataset['convert_bohr']
        self.properties = dataset['properties']
        self.common_properties = common_properties
        self.selected_dataset = selected_dataset
        self.target_num_node_features = int(
            target_num_node_features
        )

        print(
            f'Loading MolecularHDF5Dataset from: {self.path}'
        )

        self.dataset = MolecularHDF5Dataset(
            path_to_hdf5=self.path
        )

        print(
            f'Dataset length reported by '
            f'MolecularHDF5Dataset: {len(self.dataset)}'
        )

        dipole_attr = self.properties.get('dipole')
        self.has_dipole = bool(dipole_attr)

        bond_attr = self.properties.get('bond_orders')
        self.has_bond_orders = bool(bond_attr)

        print(
            f"[{self.datatype}] "
            f"has_dipole={self.has_dipole} "
            f"(attr={dipole_attr!r}), "
            f"has_bond_orders={self.has_bond_orders} "
            f"(attr={bond_attr!r})"
        )

        self.data_list = []
        id_attr = self.properties.get('id')
        invalid_count = 0

        for i, sample in enumerate(
            tqdm(
                self.dataset,
                desc='Converting molecule samples'
            )
        ):
            if max_samples and i >= max_samples:
                break

            try:
                graph = self._convert_to_graph(sample)

                if graph is not None:
                    if not validate_graph(
                        graph,
                        index=i,
                        verbose=False
                    ):
                        invalid_count += 1

                        print(
                            f'\n❌ Invalid graph generated '
                            f'at index {i}'
                        )

                        validate_graph(
                            graph,
                            index=i,
                            verbose=True
                        )

                        continue

                    self.data_list.append(graph)

                    if i < 5:
                        print(
                            f"\nSample {i}: "
                            f"ID={getattr(sample, id_attr, '<unknown>')}"
                        )
                        print(
                            '  num atoms:',
                            graph.x.shape[0]
                        )
                        print(
                            '  node features shape:',
                            graph.x.shape
                        )
                        print(
                            '  edge_index shape:',
                            graph.edge_index.shape
                        )
                        print(
                            '  edge_attr shape:',
                            graph.edge_attr.shape
                        )
                        print(
                            '  y_charge shape:',
                            graph.y_charge.shape
                        )
                        print(
                            '  y_bond shape:',
                            graph.y_bond.shape
                        )
                        print(
                            '  total_charge shape:',
                            graph.total_charge.shape
                        )

                        if hasattr(graph, 'y_dipole'):
                            print(
                                '  y_dipole shape:',
                                graph.y_dipole.shape
                            )

            except Exception as e:
                invalid_count += 1

                warnings.warn(
                    f"Skipping sample "
                    f"{getattr(sample, id_attr, '<unknown>')} "
                    f"due to error: {e}"
                )
                print(f"Exception: {type(e).__name__}: {e!r}")
                import traceback
                traceback.print_exc()

        print('\nGraph conversion finished.')
        print(f'Valid graphs  : {len(self.data_list)}')
        print(f'Invalid graphs: {invalid_count}')

        if len(self.data_list) == 0:
            raise RuntimeError(
                f'No valid graphs were created from '
                f'{self.datatype.upper()}. '
                f'Check dataset keys and preprocessing.'
            )

        self.data, self.slices = self.collate(
            self.data_list
        )

        print(
            f'\n✅ Total valid graphs collected: '
            f'{len(self.data_list)}'
        )

        self.validate_all_graphs()

    def _convert_to_graph(self, s):

        if 'atomic_numbers' not in self.common_properties:
            return None

        number_attr = self.properties.get(
            'atomic_numbers'
        )

        if (
            number_attr is not None
            and hasattr(s, number_attr)
            and getattr(s, number_attr) is not None
        ):
            numbers_np = np.asarray(
                getattr(s, number_attr)
            )

            if numbers_np.ndim > 1:
                numbers_np = np.squeeze(numbers_np)

            numbers = torch.as_tensor(
                numbers_np,
                dtype=torch.long
            ).reshape(-1)
        else:
            warnings.warn(
                f"Sample missing atomic number attribute "
                f"'{number_attr}'; skipping."
            )
            return None

        N = numbers.shape[0]

        if N == 0:
            return None

        if 'coordinates' not in self.common_properties:
            return None

        coord_attr = self.properties.get(
            'coordinates'
        )

        if (
            coord_attr is not None
            and hasattr(s, coord_attr)
            and getattr(s, coord_attr) is not None
        ):
            coords = np.asarray(
                getattr(s, coord_attr),
                dtype=float
            )

            if self.convert_bohr:
                coords = (
                    coords * BOHR_TO_ANGSTROM
                )

            pos = torch.as_tensor(
                coords,
                dtype=torch.float32
            )
        else:
            warnings.warn(
                f"Sample missing coordinate attribute "
                f"'{coord_attr}'; skipping."
            )
            return None

        if pos.ndim != 2 or pos.shape != (N, 3):
            warnings.warn(
                f'Invalid coordinate shape '
                f'{tuple(pos.shape)} for N={N}; skipping.'
            )
            return None

        if 'charges' not in self.common_properties:
            return None

        charge_attr = self.properties.get(
            'charges'
        )

        if (
            charge_attr is not None
            and hasattr(s, charge_attr)
            and getattr(s, charge_attr) is not None
        ):
            arr = np.asarray(
                getattr(s, charge_attr),
                dtype=float
            ).reshape(-1)

            if arr.shape[0] != N:
                warnings.warn(
                    f'Charge array length ({arr.shape[0]}) '
                    f'does not match number of atoms ({N}); skipping.'
                )
                return None

            y_charge = torch.as_tensor(
                arr,
                dtype=torch.float32
            ).reshape(N, 1)
        else:
            warnings.warn(
                f"Sample missing charge attribute "
                f"'{charge_attr}'; skipping."
            )
            return None

        edge_index = None
        y_bond = None

        if self.has_bond_orders:
            bond_attr = self.properties.get(
                'bond_orders'
            )

            if (
                bond_attr is not None
                and hasattr(s, bond_attr)
                and getattr(s, bond_attr) is not None
            ):
                mb = np.asarray(
                    getattr(s, bond_attr)
                )
                

                if mb.ndim == 2 and mb.shape[1] >= 3:
                    pairs = mb[:, :2].astype(int)
                    bos = mb[:, 2].astype(float)

                    rows = []
                    cols = []
                    bos_rep = []

                    for (i, j), bo in zip(
                        pairs.tolist(),
                        bos.tolist()
                    ):
                        rows.extend([i, j])
                        cols.extend([j, i])
                        if self.datatype != 'ddec4':
                            bos_rep.extend([bo, bo])

                    edge_index = torch.as_tensor(
                        [rows, cols],
                        dtype=torch.long
                    ).reshape(2, -1)

                    if self.datatype != 'ddec4':
                        y_bond = torch.as_tensor(
                            bos_rep,
                            dtype=torch.float32
                        ).reshape(-1, 1)
                    else:
                        y_bond = torch.zeros(
                            edge_index.shape[1],
                            1,
                            dtype=torch.float32
                        )

        if edge_index is None:
            print("As edge index is None, computing radius graph with r=3.5, loop=False, max_num_neighbors=32")
            edge_index = radius_graph(
                pos,
                r=3.5,
                loop=False,
                max_num_neighbors=32
            )

            y_bond = torch.zeros(
                edge_index.shape[1],
                1,
                dtype=torch.float32
            )

        E = edge_index.shape[1]

        if y_bond.shape != (E, 1):
            warnings.warn(
                f'Bond target shape {tuple(y_bond.shape)} '
                f'does not match (E,1)=({E},1); skipping.'
            )
            return None

        y_dipole = None

        if self.has_dipole:
            dipole_attr = self.properties.get(
                'dipole'
            )

            if (
                dipole_attr is not None
                and hasattr(s, dipole_attr)
                and getattr(s, dipole_attr) is not None
            ):
                dip = np.asarray(
                    getattr(s, dipole_attr),
                    dtype=float
                )

                if dip.ndim == 0:
                    y_dipole = torch.as_tensor(
                        [float(dip)],
                        dtype=torch.float32
                    ).reshape(1)

                elif dip.size == 3:
                    y_dipole = torch.as_tensor(
                        dip,
                        dtype=torch.float32
                    ).reshape(3)

                else:
                    warnings.warn(
                        f'Unexpected dipole shape '
                        f'{dip.shape}; skipping dipole.'
                    )

        node_feature_list = []

        z_np = np.asarray(
            getattr(
                s,
                self.properties['atomic_numbers']
            )
        ).reshape(-1)

        z = torch.as_tensor(
            z_np,
            dtype=torch.float32
        ).reshape(-1, 1)

        z2 = z ** 2

        node_feature_list.append(z)
        node_feature_list.append(z2)

        electronegativity_vals = []
        radius_vals = []

        for atom_z in z_np:
            en, rad = get_element_properties(
                atom_z
            )
            electronegativity_vals.append(en)
            radius_vals.append(rad)

        en_tensor = torch.as_tensor(
            electronegativity_vals,
            dtype=torch.float32
        ).reshape(-1, 1)

        rad_tensor = torch.as_tensor(
            radius_vals,
            dtype=torch.float32
        ).reshape(-1, 1)

        node_feature_list.append(en_tensor)
        node_feature_list.append(rad_tensor)

        bc_tensor = compute_betweenness_centrality(
            edge_index,
            N
        )

        node_feature_list.append(bc_tensor)
        row, col = edge_index
        
        
        
        from rdkit import Chem
        # z_np = z.cpu().numpy()
        periodic_table = Chem.GetPeriodicTable()
        valence_electrons = torch.tensor(
            [periodic_table.GetNOuterElecs(int(atomic_num)) for atomic_num in z_np],
            dtype=torch.float32,
            device=z.device
        ).reshape(-1, 1)

        node_feature_list.append(valence_electrons)

        edge_vec = pos[row] - pos[col]

        sigma = 1.0  # Angstrom

        radial_weight = torch.exp(
            -(torch.norm(edge_vec, dim=1) ** 2) / (2 * sigma ** 2)
        )

        radial_density = torch.zeros(
            z.size(0),
            dtype=torch.float32,
            device=z.device
        )

        radial_density.index_add_(
            0,
            row,
            radial_weight
        )

        radial_density = radial_density.reshape(-1, 1)

        node_feature_list.append(radial_density)
        ionization = torch.tensor(
            [
                IONIZATION_ENERGY_CACHE[int(atomic_num)] for atomic_num in z_np
            ],
            dtype = torch.float32,
            device = z.device
        ).reshape(-1, 1)

        node_feature_list.append(ionization)

        # hydrogen_mask =(z_np[col] == 1.0)
        # h_neighbor_count = torch.zeros(
        #         N,
        #         dtype=torch.float32
        # )
        # h_neighbor_count.index_add_(
        #         0,
        #         torch.as_tensor(row, dtype=torch.long),
        #         torch.as_tensor(hydrogen_mask, dtype=torch.float32)
        # )
        # h_neighbor_count = h_neighbor_count.reshape(-1, 1)
        h_neighbor_count = torch.zeros(N, dtype=torch.float32)
        h_neighbor_count.index_add_(0, row, (numbers[col] == 1).float())
        h_neighbor_count = h_neighbor_count.reshape(-1, 1)
        node_feature_list.append(h_neighbor_count)


        if self.selected_dataset != 'all':

            if self.datatype == 'lnqm':

                is_ln = torch.as_tensor(
                    [
                        1.0
                        if int(np.asarray(atom_z).item())
                        in LANTHANIDE_ELEMENTS
                        else 0.0
                        for atom_z in z_np
                    ],
                    dtype=torch.float32
                ).reshape(-1, 1)

                unpaired_electrons = int(
                    s.unpaired_e.item()
                )

                f_occupancies = []
                oxidation_states = []
                j_quantum_numbers = []

                for atom_z in z_np:

                    atom_z = int(
                        np.asarray(atom_z).item()
                    )

                    if 57 <= atom_z <= 71:
                        ox_state = float(
                            get_oxidation_state(
                                atom_z,
                                unpaired_electrons
                            )
                        )

                        f_occ = float(
                            atom_z - 54 - ox_state
                        )

                        f_occ = max(
                            0.0,
                            min(14.0, f_occ)
                        )

                        j_val = float(
                            get_j_quantum_number(
                                atom_z,
                                unpaired_electrons
                            )
                        )

                    else:
                        ox_state = 0.0
                        f_occ = 0.0
                        j_val = 0.0

                    oxidation_states.append(
                        ox_state
                    )
                    f_occupancies.append(
                        f_occ
                    )
                    j_quantum_numbers.append(
                        j_val
                    )

                ox_tensor = torch.as_tensor(
                    oxidation_states,
                    dtype=torch.float32
                ).reshape(-1, 1)

                f_occ_tensor = torch.as_tensor(
                    f_occupancies,
                    dtype=torch.float32
                ).reshape(-1, 1)

                j_tensor = torch.as_tensor(
                    j_quantum_numbers,
                    dtype=torch.float32
                ).reshape(-1, 1)

                node_feature_list.extend(
                    [
                        is_ln,
                        ox_tensor,
                        f_occ_tensor,
                        j_tensor
                    ]
                )

            elif self.datatype == 'tmqm':

                is_tm = torch.as_tensor(
                    [
                        1.0
                        if int(np.asarray(atom_z).item())
                        in TM_ELEMENTS
                        else 0.0
                        for atom_z in z_np
                    ],
                    dtype=torch.float32
                ).reshape(-1, 1)

                valence_tensor = torch.as_tensor(
                    np.asarray(s.atomic_valence),
                    dtype=torch.float32
                ).reshape(-1, 1)

                node_feature_list.extend(
                    [
                        is_tm,
                        valence_tensor
                    ]
                )

            elif self.datatype == 'ddec4':
                pass

            else:
                raise ValueError(
                    f'Unsupported dataset type: '
                    f'{self.datatype}'
                )

        node_features = torch.cat(
            node_feature_list,
            dim=1
        )

        current_features = node_features.shape[1]
        target_features = self.target_num_node_features

        if current_features > target_features:
            raise RuntimeError(
                f'{self.datatype.upper()} generated '
                f'{current_features} node features, '
                f'but config specifies '
                f'num_node_features={target_features}.'
            )

        if current_features < target_features:
            node_features = torch.cat(
                [
                    node_features,
                    torch.zeros(
                        N,
                        target_features - current_features,
                        dtype=torch.float32
                    )
                ],
                dim=1
            )

        row, col = edge_index

        edge_vec = pos[row] - pos[col]
        edge_dist = edge_vec.norm(
            dim=1,
            keepdim=True
        )

        inverse_edge_dist = (
            1.0 /
            (edge_dist + 1e-05)
        )

        edge_en_src = en_tensor[row]
        edge_en_dst = en_tensor[col]

        signed_delta_en = (
            edge_en_dst - edge_en_src
        )

        abs_delta_en = torch.abs(
            signed_delta_en
        )

        sum_radii = (
            rad_tensor[row] +
            rad_tensor[col]
        )

        edge_features = torch.cat(
            [
                edge_dist,
                inverse_edge_dist,
                abs_delta_en,
                sum_radii,
                signed_delta_en
            ],
            dim=1
        )

        if 'total_charge' not in self.common_properties:
            warnings.warn(
                'Molecular charges are not available '
                'in the selected dataset(s); skipping.'
            )
            return None

        total_charge_attr = self.properties.get(
            'total_charge'
        )

        if (
            total_charge_attr is not None
            and hasattr(s, total_charge_attr)
            and getattr(s, total_charge_attr) is not None
        ):
            total_charge_value = getattr(
                s,
                total_charge_attr
            )

            total_charge = torch.as_tensor(
                total_charge_value,
                dtype=torch.float32
            ).reshape(-1)

            if total_charge.numel() != 1:
                warnings.warn(
                    f'Unexpected total_charge shape/value '
                    f'{np.asarray(total_charge_value).shape}; '
                    f'skipping sample.'
                )
                return None

            total_charge = total_charge.reshape(1)

        else:
            total_charge = torch.as_tensor(
                y_charge.sum(),
                dtype=torch.float32
            ).reshape(1)

        data = Data(
            pos=pos,
            z=numbers,
            x=node_features,
            edge_index=edge_index,
            edge_attr=edge_features,
            y_charge=y_charge,
            y_bond=y_bond,
            total_charge=total_charge
        )

        data.dataset_type = (
            0
            if self.datatype == 'lnqm'
            else 1
            if self.datatype == 'tmqm'
            else 2
        )

        if y_dipole is not None:
            data.y_dipole = y_dipole

        id_attr = self.properties.get('id')

        if (
            id_attr is not None
            and hasattr(s, id_attr)
            and getattr(s, id_attr) is not None
        ):
            data.id = str(
                getattr(s, id_attr)
            )
        else:
            data.id = None

        if self.datatype == 'lnqm':

            if hasattr(s, 'ln_element'):
                data.stratify_label = s.ln_element
            else:
                ln_candidates = [
                    int(z)
                    for z in numbers.tolist()
                    if 57 <= int(z) <= 71
                ]

                data.stratify_label = (
                    f'Ln{ln_candidates[0]}'
                    if ln_candidates
                    else 'Unknown'
                )

        elif self.datatype == 'tmqm':

            tm_candidates = [
                int(z)
                for z in numbers.tolist()
                if int(z) in TM_ELEMENTS
            ]

            data.stratify_label = (
                TM_ELEMENTS[tm_candidates[0]]
                if tm_candidates
                else 'Unknown'
            )

        return data

    def validate_all_graphs(self, max_report=10):

        print('\n' + '=' * 80)
        print(
            f'VALIDATING {self.datatype.upper()} '
            f'GRAPH DATASET'
        )
        print('=' * 80)

        invalid = []

        for i in range(len(self.data_list)):

            graph = self.data_list[i]

            if not validate_graph(
                graph,
                index=i,
                verbose=False
            ):
                invalid.append(i)

                if len(invalid) <= max_report:
                    validate_graph(
                        graph,
                        index=i,
                        verbose=True
                    )

        if invalid:
            raise RuntimeError(
                f'Dataset validation failed. '
                f'{len(invalid)} invalid graphs found.'
            )

        print(
            f'✅ All {len(self.data_list)} graphs '
            f'passed schema validation.'
        )

        print('Required target shapes:')
        print('  y_charge     = (N, 1)')
        print('  y_bond       = (E, 1)')
        print('  total_charge = (1,)')

        if self.has_dipole:
            print(
                '  y_dipole     = (3,) when present'
            )

    def stratified_split(
        self,
        val_frac,
        test_frac,
        seed=42
    ):
        if self.datatype == 'ddec4':
            return self._rare_element_split(
                val_frac,
                test_frac,
                seed
            )

        elif self.datatype in {'lnqm', 'tmqm'}:
            return self._label_based_split(
                val_frac,
                test_frac,
                seed
            )

        else:
            raise ValueError(
                'Unknown dataset type'
            )

    def _label_based_split(
        self,
        val_frac,
        test_frac,
        seed=42
    ):
        rng = random.Random(seed)

        label_to_indices = defaultdict(list)

        for i, data in enumerate(self):
            label = getattr(
                data,
                'stratify_label',
                'Unknown'
            )
            label_to_indices[label].append(i)

        train_idx = []
        val_idx = []
        test_idx = []

        for label, indices in label_to_indices.items():

            n_total = len(indices)

            if n_total < 3:
                train_idx.extend(indices)
                continue

            rng.shuffle(indices)

            n_val = int(
                n_total * val_frac
            )

            n_test = int(
                n_total * test_frac
            )

            val_idx.extend(
                indices[:n_val]
            )

            test_idx.extend(
                indices[
                    n_val:n_val + n_test
                ]
            )

            train_idx.extend(
                indices[
                    n_val + n_test:
                ]
            )

        train = torch.utils.data.Subset(
            self,
            train_idx
        )

        val = torch.utils.data.Subset(
            self,
            val_idx
        )

        test = torch.utils.data.Subset(
            self,
            test_idx
        )

        return train, val, test

    def _rare_element_split(
        self,
        val_frac,
        test_frac,
        seed=42
    ):
        rng = random.Random(seed)

        remaining_indices = list(
            range(len(self))
        )

        train_idx = []
        val_idx = []
        test_idx = []

        while remaining_indices:

            element_counter = Counter()

            for idx in remaining_indices:

                graph = self.data_list[idx]

                unique_elements = set(
                    graph.z.tolist()
                )

                element_counter.update(
                    unique_elements
                )

            if len(element_counter) == 0:
                break

            rare_element = min(
                element_counter,
                key=element_counter.get
            )

            selected = []
            remaining = []

            for idx in remaining_indices:

                graph = self.data_list[idx]

                if rare_element in graph.z.tolist():
                    selected.append(idx)
                else:
                    remaining.append(idx)

            if len(selected) < 3:
                train_idx.extend(selected)
                remaining_indices = remaining
                continue

            rng.shuffle(selected)

            n_total = len(selected)

            n_val = int(
                n_total * val_frac
            )

            n_test = int(
                n_total * test_frac
            )

            val_idx.extend(
                selected[:n_val]
            )

            test_idx.extend(
                selected[
                    n_val:n_val + n_test
                ]
            )

            train_idx.extend(
                selected[
                    n_val + n_test:
                ]
            )

            remaining_indices = remaining

        train = torch.utils.data.Subset(
            self,
            train_idx
        )

        val = torch.utils.data.Subset(
            self,
            val_idx
        )

        test = torch.utils.data.Subset(
            self,
            test_idx
        )

        return train, val, test


def validate_subset(
    subset,
    name,
    max_report=10
):
    print('\n' + '-' * 80)
    print(f'VALIDATING {name}')
    print('-' * 80)

    invalid = []

    for i in range(len(subset)):

        graph = subset[i]

        if not validate_graph(
            graph,
            index=i,
            verbose=False
        ):
            invalid.append(i)

            if len(invalid) <= max_report:
                print(
                    f'\n❌ Invalid graph in '
                    f'{name}: {i}'
                )

                validate_graph(
                    graph,
                    index=i,
                    verbose=True
                )

    if invalid:
        raise RuntimeError(
            f'{name} validation failed: '
            f'{len(invalid)} invalid graphs.'
        )

    print(
        f'✅ {name}: all {len(subset)} '
        f'graphs passed.'
    )


def main(config_path):

    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)

    selected_dataset = (
        cfg['data']['selected_dataset']
        .lower()
    )

    datasets_cfg = cfg['data']['datasets']

    num_features_cfg = cfg['model']['num_node_features']

    if selected_dataset == 'all':
        print('We have selected all')

        selected_datasets = [
            {
                'datatype': name,
                **dataset_config
            }
            for name, dataset_config
            in datasets_cfg.items()
        ]

        num_node_features = int(
            num_features_cfg['all']
        )

    else:

        if selected_dataset not in datasets_cfg:
            raise ValueError(
                f'Unknown datatype: '
                f'{selected_dataset}'
            )

        selected_datasets = [
            {
                'datatype': selected_dataset,
                **datasets_cfg[selected_dataset]
            }
        ]

        num_node_features = int(
            num_features_cfg[selected_dataset]
        )

    if not selected_datasets:
        raise ValueError(
            f'Unknown datatype: '
            f'{selected_dataset}'
        )

    common_properties = None

    for ds in selected_datasets:

        props = {
            key
            for key, value
            in ds['properties'].items()
            if value is not None
            and value != ''
        }

        print(
            f"\n{ds['datatype']} properties : "
            f'{props}'
        )

        if common_properties is None:
            common_properties = props
        else:
            common_properties &= props

    print(
        f'\ncommon properties: '
        f'{common_properties}'
    )

    required_properties = {
        'atomic_numbers',
        'coordinates',
        'charges',
        'total_charge'
    }

    missing_required = (
        required_properties -
        common_properties
    )

    if missing_required:
        raise ValueError(
            f'The following REQUIRED properties '
            f'are missing from at least one selected '
            f'dataset and must be present in all of them: '
            f'{missing_required}'
        )

    all_train = []
    all_val = []
    all_test = []

    for i, dataset in enumerate(
        selected_datasets
    ):

        print('\n' + '=' * 80)
        print(
            f"For {i + 1} dataset type: "
            f"{dataset['datatype'].upper()}"
        )
        print('=' * 80)

        ds = BaseGraphDataset(
            dataset,
            selected_dataset,
            common_properties,
            target_num_node_features=num_node_features,
            max_samples=None
        )

        print(
            f'\n✅ Converted {len(ds)} graphs total.'
        )

        train, val, test = ds.stratified_split(
            cfg['data']['val_frac'],
            cfg['data']['test_frac']
        )

        print(
            '\nTrain:',
            count_distribution(train)
        )

        print(
            '\nVal:',
            count_distribution(val)
        )

        print(
            '\nTest:',
            count_distribution(test)
        )

        if hasattr(
            ds._data,
            'stratify_label'
        ):
            del ds._data.stratify_label
            print(
                '✅ Removed temporary stratify_label'
            )
        else:
            print(
                'ℹ️ No stratify_label found'
            )

        if len(ds) > 0:

            each = ds[0]

            print('\nFirst graph:')
            print(each)

            validate_graph(
                each,
                index=0,
                verbose=True
            )

        print(
            '\n✅ Stratified split complete:'
        )

        print(
            f'   Train: {len(train)}'
        )

        print(
            f'   Val  : {len(val)}'
        )

        print(
            f'   Test : {len(test)}'
        )

        all_train.append(train)
        all_val.append(val)
        all_test.append(test)

    print('\n' + '=' * 80)
    print('CREATING FINAL CONCATENATED DATASETS')
    print('=' * 80)

    train_dataset = ConcatDataset(
        all_train
    )

    val_dataset = ConcatDataset(
        all_val
    )

    test_dataset = ConcatDataset(
        all_test
    )

    print(
        f'Train: {len(train_dataset)}'
    )

    print(
        f'Val  : {len(val_dataset)}'
    )

    print(
        f'Test : {len(test_dataset)}'
    )

    print('\n' + '=' * 80)
    print('FINAL DATASET VALIDATION')
    print('=' * 80)

    validate_subset(
        train_dataset,
        'TRAIN DATASET'
    )

    validate_subset(
        val_dataset,
        'VALIDATION DATASET'
    )

    validate_subset(
        test_dataset,
        'TEST DATASET'
    )

    print('\n' + '=' * 80)
    print('PYG BATCHING SANITY TEST')
    print('=' * 80)

    from torch_geometric.loader import DataLoader

    for name, dataset in [
        ('TRAIN', train_dataset),
        ('VAL', val_dataset),
        ('TEST', test_dataset)
    ]:

        if len(dataset) == 0:
            continue

        print(
            f'\nTesting {name} batch_size=50...'
        )

        loader = DataLoader(
            dataset,
            batch_size=50,
            shuffle=False
        )

        try:

            batch = next(iter(loader))

            print(
                f'  ✅ {name} batch works'
            )

            print(
                f'     graphs      : '
                f'{batch.num_graphs}'
            )

            print(
                f'     nodes       : '
                f'{batch.x.shape[0]}'
            )

            print(
                f'     edges       : '
                f'{batch.edge_index.shape[1]}'
            )

            print(
                f'     y_charge    : '
                f'{tuple(batch.y_charge.shape)}'
            )

            print(
                f'     y_bond      : '
                f'{tuple(batch.y_bond.shape)}'
            )

            print(
                f'     total_charge: '
                f'{tuple(batch.total_charge.shape)}'
            )

            if hasattr(batch, 'y_dipole'):
                print(
                    f'     y_dipole    : '
                    f'{tuple(batch.y_dipole.shape)}'
                )

        except Exception as e:

            print(
                f'\n❌ {name} BATCHING FAILED'
            )

            print(
                f'Error: {e}'
            )

            raise

    if selected_dataset == 'all':

        split_cfg = cfg['data']['splits']['all']

    else:

        split_cfg = cfg['data']['splits'][
            selected_dataset
        ]

    train_path = split_cfg['train_file']
    val_path = split_cfg['val_file']
    test_path = split_cfg['test_file']

    print('\n' + '=' * 80)
    print('SAVING DATASETS')
    print('=' * 80)

    print(
        f'Train -> {train_path}'
    )

    print(
        f'Val   -> {val_path}'
    )

    print(
        f'Test  -> {test_path}'
    )

    Path(train_path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    Path(val_path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    Path(test_path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(
        train_dataset,
        train_path
    )

    torch.save(
        val_dataset,
        val_path
    )

    torch.save(
        test_dataset,
        test_path
    )

    print(
        '\n✅ Saved datasets successfully.'
    )

    print('\n' + '=' * 80)
    print('FINAL DATASET SUMMARY')
    print('=' * 80)

    print(
        f'Train      : {len(train_dataset)}'
    )

    print(
        f'Validation : {len(val_dataset)}'
    )

    print(
        f'Test       : {len(test_dataset)}'
    )

    print('\nSchema:')

    print(
        f'  x              : '
        f'(N, {num_node_features})'
    )

    print(
        '  pos            : (N, 3)'
    )

    print(
        '  z              : (N,)'
    )

    print(
        '  edge_index     : (2, E)'
    )

    print(
        '  edge_attr      : (E, 5)'
    )

    print(
        '  y_charge       : (N, 1)'
    )

    print(
        '  y_bond         : (E, 1)'
    )

    print(
        '  total_charge   : (1,)'
    )

    print(
        '  y_dipole       : '
        '(3,) when present '
        '(per-dataset, not globally required)'
    )

    print(
        '\n✅ PREPROCESSING AND '
        'VALIDATION COMPLETE.'
    )


if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--config',
        default='config.yaml',
        help='Path to config.yaml'
    )

    args = parser.parse_args()
    
    main(args.config)