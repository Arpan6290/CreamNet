# import argparse
# import io
# import os
# import random
# import sys

# import torch

# ROOT = os.path.dirname(os.path.abspath(__file__))
# PROJECT_ROOT = os.path.abspath(os.path.join(ROOT, ".."))

# sys.path.insert(0, PROJECT_ROOT)
# sys.path.insert(0, os.path.join(PROJECT_ROOT, "models"))
# sys.path.insert(0, os.path.join(PROJECT_ROOT, "preprocess"))
# sys.path.insert(0, os.path.join(PROJECT_ROOT, "experiments"))

# from utils import (
#     load_model,
#     load_config,
#     get_device,
#     load_dataset,
#     to_batch,
#     get_dataset_id,
# )

# from all_preprocess_stratify import BaseGraphDataset

# from torch_geometric.explain import Explainer
# from torch_geometric.explain.algorithm import GNNExplainer

# from rdkit import Chem
# from rdkit.Chem.Draw import rdMolDraw2D
# from rdkit.Chem import rdDepictor

# from PIL import Image, ImageDraw

# import matplotlib

# matplotlib.use("Agg")

# import matplotlib.colorbar
# import matplotlib.colors
# import matplotlib.pyplot as plt


# class WrapperModel(torch.nn.Module):
#     def __init__(self, model, data, task_type="charge"):
#         super().__init__()
#         self.model = model
#         self.task_type = task_type
#         self.data = data

#     def forward(self, x, edge_index, edge_attr, pos):
#         data = self.data.clone()

#         data.x = x
#         data.edge_index = edge_index
#         data.edge_attr = edge_attr
#         data.pos = pos

#         predicted_charges, predicted_dipole, predicted_mbo = self.model(data)

#         dataset_id = get_dataset_id(data)

#         if self.task_type == "charge":
#             target_mask = torch.zeros(
#                 data.x.size(0),
#                 dtype=torch.bool,
#                 device=data.x.device
#             )

#             if dataset_id == 0:
#                 z = data.z.int()
#                 target_mask = (z >= 57) & (z <= 71)

#             elif dataset_id == 1:
#                 z = data.z.int()
#                 target_mask = (
#                     ((z >= 21) & (z <= 30)) |
#                     ((z >= 39) & (z <= 48)) |
#                     ((z >= 72) & (z <= 80)) |
#                     ((z >= 104) & (z <= 112))
#                 )

#             elif dataset_id == 2:
#                 target_mask[:] = True

#             if not target_mask.any():
#                 raise RuntimeError(
#                     "No valid target atom found for charge attribution."
#                 )

#             return predicted_charges[target_mask][0].view(1)

#         elif self.task_type == "mbo":
#             src, dst = data.edge_index

#             if dataset_id in (0, 1):
#                 target_mask = torch.zeros(
#                     data.x.size(0),
#                     dtype=torch.bool,
#                     device=data.x.device
#                 )

#                 if dataset_id == 0:
#                     z = data.z.int()
#                     target_mask = (z >= 57) & (z <= 71)

#                 elif dataset_id == 1:
#                     z = data.z.int()
#                     target_mask = (
#                         ((z >= 21) & (z <= 30)) |
#                         ((z >= 39) & (z <= 48)) |
#                         ((z >= 72) & (z <= 80)) |
#                         ((z >= 104) & (z <= 112))
#                     )

#                 target_indices = torch.where(target_mask)[0]

#                 if target_indices.numel() == 0:
#                     raise RuntimeError(
#                         "No valid metal center found for MBO attribution."
#                     )

#                 target_idx = target_indices[0]

#                 edge_mask = (
#                     (src == target_idx) |
#                     (dst == target_idx)
#                 )

#             elif dataset_id == 2:
#                 edge_mask = torch.ones(
#                     src.size(0),
#                     dtype=torch.bool,
#                     device=src.device
#                 )

#             else:
#                 raise ValueError(
#                     f"Unknown dataset id: {dataset_id}"
#                 )

#             selected_mbo = predicted_mbo[edge_mask].view(-1)

#             if selected_mbo.numel() == 0:
#                 raise RuntimeError(
#                     "No valid edges found for MBO attribution."
#                 )

#             return selected_mbo.mean().view(1)

#         elif self.task_type == "dipole":
#             return predicted_dipole[0, 0].view(1)

#         else:
#             raise ValueError(
#                 f"Unknown task type: {self.task_type}"
#             )


# def get_dataset_name(graph):
#     dataset_id = get_dataset_id(graph)

#     return {
#         0: "lnqm",
#         1: "tmqm",
#         2: "ddec4"
#     }[dataset_id]


# def explain(data, model, task_type="charge"):
#     wrapper = WrapperModel(
#         model=model,
#         data=data,
#         task_type=task_type
#     )

#     explainer = Explainer(
#         model=wrapper,
#         algorithm=GNNExplainer(
#             epochs=50,
#             lr=0.01
#         ),
#         explanation_type="model",
#         node_mask_type="object",
#         edge_mask_type=None,
#         model_config=dict(
#             mode="regression",
#             task_level="graph",
#             return_type="raw"
#         )
#     )

#     explanation = explainer(
#         x=data.x,
#         edge_index=data.edge_index,
#         edge_attr=data.edge_attr,
#         pos=data.pos
#     )

#     return explanation


# def normalize_scores(scores):
#     scores = scores.detach().cpu().float()

#     if scores.numel() == 0:
#         return scores

#     min_value = scores.min()
#     max_value = scores.max()

#     if max_value <= min_value:
#         return torch.zeros_like(scores)

#     scores = scores - min_value
#     scores = scores / (max_value - min_value)

#     return scores


# def visualization_scores(scores):
#     scores = scores.clone()

#     scores = torch.sqrt(scores)

#     if scores.max() > 0:
#         scores = scores / scores.max()

#     return scores


# def print_top_atoms(graph, scores, top_k=10):
#     top_k = min(
#         top_k,
#         scores.numel()
#     )

#     top_indices = torch.argsort(
#         scores,
#         descending=True
#     )[:top_k]

#     print(f"\nTop {top_k} atoms:")

#     for atom_idx in top_indices:
#         atom_idx = int(atom_idx)

#         atomic_number = int(
#             graph.z[atom_idx]
#             .detach()
#             .cpu()
#             .item()
#         )

#         score = float(
#             scores[atom_idx]
#         )

#         print(
#             f"Atom {atom_idx}: "
#             f"Z={atomic_number}, "
#             f"Attribution={score:.6f}"
#         )


# def get_covalent_radius(atomic_number):
#     radii = {
#         1: 0.31,
#         5: 0.84,
#         6: 0.76,
#         7: 0.71,
#         8: 0.66,
#         9: 0.57,
#         14: 1.11,
#         15: 1.07,
#         16: 1.05,
#         17: 1.02,
#         35: 1.20,
#         53: 1.39,
#     }

#     return radii.get(
#         int(atomic_number),
#         1.00
#     )


# def create_molecule(graph):
#     atomic_numbers = (
#         graph.z.detach()
#         .cpu()
#         .long()
#         .tolist()
#     )

#     edge_index = (
#         graph.edge_index
#         .detach()
#         .cpu()
#         .long()
#     )

#     positions = (
#         graph.pos.detach()
#         .cpu()
#         .float()
#     )

#     mol = Chem.RWMol()

#     for atomic_number in atomic_numbers:
#         mol.AddAtom(
#             Chem.Atom(
#                 int(atomic_number)
#             )
#         )

#     dataset_id = get_dataset_id(graph)

#     if hasattr(graph, "y_bond"):
#         bond_orders = (
#             graph.y_bond.detach()
#             .cpu()
#             .view(-1)
#             .tolist()
#         )
#     else:
#         bond_orders = []

#     added_bonds = set()

#     if dataset_id in (0, 1):
#         for edge_idx, (src, dst) in enumerate(
#             edge_index.t().tolist()
#         ):
#             src = int(src)
#             dst = int(dst)

#             if src == dst:
#                 continue

#             if edge_idx >= len(bond_orders):
#                 continue

#             bond_order = float(
#                 bond_orders[edge_idx]
#             )

#             if bond_order < 0.2:
#                 continue

#             bond_key = tuple(
#                 sorted(
#                     (src, dst)
#                 )
#             )

#             if bond_key in added_bonds:
#                 continue

#             try:
#                 mol.AddBond(
#                     src,
#                     dst,
#                     Chem.BondType.SINGLE
#                 )

#                 added_bonds.add(
#                     bond_key
#                 )

#             except RuntimeError:
#                 pass

#     elif dataset_id == 2:
#         num_atoms = len(atomic_numbers)

#         for i in range(num_atoms):
#             for j in range(i + 1, num_atoms):
#                 distance = float(
#                     torch.linalg.norm(
#                         positions[i] -
#                         positions[j]
#                     )
#                 )

#                 ri = get_covalent_radius(
#                     atomic_numbers[i]
#                 )

#                 rj = get_covalent_radius(
#                     atomic_numbers[j]
#                 )

#                 cutoff = 1.25 * (ri + rj)

#                 if distance > 0.4 and distance <= cutoff:
#                     try:
#                         mol.AddBond(
#                             i,
#                             j,
#                             Chem.BondType.SINGLE
#                         )

#                         added_bonds.add(
#                             (i, j)
#                         )

#                     except RuntimeError:
#                         pass

#     mol = mol.GetMol()

#     try:
#         rdDepictor.Compute2DCoords(mol)
#     except Exception:
#         pass

#     return mol


# def draw_original_molecule(
#     mol,
#     width,
#     height
# ):
#     drawer = rdMolDraw2D.MolDraw2DCairo(
#         width,
#         height
#     )

#     drawer.drawOptions().addAtomIndices = False

#     drawer.DrawMolecule(mol)

#     drawer.FinishDrawing()

#     return drawer.GetDrawingText()


# def draw_structure_attribution(
#     mol,
#     scores,
#     width,
#     height,
#     cmap_name="viridis"
# ):
#     cmap = matplotlib.colormaps[cmap_name]

#     highlight_atoms = []
#     highlight_colors = {}
#     highlight_radii = {}

#     for atom_idx, score in enumerate(
#         scores.tolist()
#     ):
#         score = float(score)

#         if score <= 0:
#             continue

#         highlight_atoms.append(
#             atom_idx
#         )

#         r, g, b, _ = cmap(score)

#         highlight_colors[atom_idx] = (
#             r,
#             g,
#             b
#         )

#         highlight_radii[atom_idx] = (
#             0.18 +
#             0.38 * score
#         )

#     drawer = rdMolDraw2D.MolDraw2DCairo(
#         width,
#         height
#     )

#     drawer.drawOptions().addAtomIndices = False

#     drawer.DrawMolecule(
#         mol,
#         highlightAtoms=highlight_atoms,
#         highlightAtomColors=highlight_colors,
#         highlightAtomRadii=highlight_radii
#     )

#     drawer.FinishDrawing()

#     return drawer.GetDrawingText()


# def render_colorbar(
#     width,
#     height,
#     cmap_name="viridis",
#     label="Normalized attribution"
# ):
#     dpi = 100

#     fig_w = width / dpi
#     fig_h = height / dpi

#     fig, ax = plt.subplots(
#         figsize=(fig_w, fig_h),
#         dpi=dpi
#     )

#     cmap = matplotlib.colormaps[cmap_name]

#     norm = matplotlib.colors.Normalize(
#         vmin=0.0,
#         vmax=1.0
#     )

#     cb = matplotlib.colorbar.ColorbarBase(
#         ax,
#         cmap=cmap,
#         norm=norm,
#         orientation="horizontal"
#     )

#     cb.set_label(label)

#     fig.tight_layout()

#     buf = io.BytesIO()

#     fig.savefig(
#         buf,
#         format="png",
#         transparent=True
#     )

#     plt.close(fig)

#     buf.seek(0)

#     return buf.read()


# def create_figure(
#     graph,
#     attribution,
#     output_path,
#     task_type,
#     cmap_name="viridis"
# ):
#     width = 1400
#     height = 900
#     colorbar_height = 120

#     mol = create_molecule(graph)

#     original_png = draw_original_molecule(
#         mol,
#         width,
#         height
#     )

#     visualization = visualization_scores(
#         attribution
#     )

#     attribution_png = draw_structure_attribution(
#         mol,
#         visualization,
#         width,
#         height,
#         cmap_name=cmap_name
#     )

#     colorbar_png = render_colorbar(
#         width,
#         colorbar_height,
#         cmap_name=cmap_name,
#         label=f"{task_type} attribution (normalized)"
#     )

#     original_img = Image.open(
#         io.BytesIO(original_png)
#     ).convert("RGB")

#     attribution_img = Image.open(
#         io.BytesIO(attribution_png)
#     ).convert("RGB")

#     colorbar_img = Image.open(
#         io.BytesIO(colorbar_png)
#     ).convert("RGBA")

#     total_height = (
#         height +
#         100 +
#         colorbar_height
#     )

#     final_img = Image.new(
#         "RGB",
#         (
#             width * 2,
#             total_height
#         ),
#         "white"
#     )

#     final_img.paste(
#         original_img,
#         (0, 100)
#     )

#     final_img.paste(
#         attribution_img,
#         (width, 100)
#     )

#     colorbar_x = width
#     colorbar_y = height + 100

#     final_img.paste(
#         colorbar_img,
#         (
#             colorbar_x,
#             colorbar_y
#         ),
#         colorbar_img
#     )

#     draw = ImageDraw.Draw(
#         final_img
#     )

#     draw.text(
#         (
#             width // 2 - 80,
#             35
#         ),
#         "Original Molecule",
#         fill="black"
#     )

#     draw.text(
#         (
#             width +
#             width // 2 - 120,
#             35
#         ),
#         f"GNNExplainer - {task_type}",
#         fill="black"
#     )

#     final_img.save(
#         output_path
#     )


# def main():
#     parser = argparse.ArgumentParser()

#     parser.add_argument(
#         "--config",
#         type=str,
#         default="config.yaml"
#     )

#     parser.add_argument(
#         "--dataset",
#         type=str,
#         default="all",
#         choices=[
#             "lnqm",
#             "tmqm",
#             "ddec4",
#             "all"
#         ]
#     )

#     parser.add_argument(
#         "--task",
#         type=str,
#         default="charge",
#         choices=[
#             "charge",
#             "mbo",
#             "dipole"
#         ]
#     )

#     parser.add_argument(
#         "--cmap",
#         type=str,
#         default="viridis"
#     )

#     parser.add_argument(
#         "--ckpt",
#         type=str,
#         default=None
#     )

#     args = parser.parse_args()

#     cfg = load_config(
#         args.config
#     )

#     device = get_device()

#     model = load_model(
#         cfg,
#         device,
#         checkpoint_path=args.ckpt
#     ).to(device)

#     model.eval()

#     if args.dataset == "all":
#         test_data = load_dataset(
#             cfg,
#             split="test",
#             dataset="all"
#         )

#         dataset_indices = {
#             "lnqm": [],
#             "tmqm": [],
#             "ddec4": []
#         }

#         for idx in range(
#             len(test_data)
#         ):
#             dataset_name = get_dataset_name(
#                 test_data[idx]
#             )

#             dataset_indices[
#                 dataset_name
#             ].append(idx)

#         print(
#             "\nTest-set counts:"
#         )

#         for dataset in [
#             "lnqm",
#             "tmqm",
#             "ddec4"
#         ]:
#             print(
#                 f"  {dataset.upper():6s}: "
#                 f"{len(dataset_indices[dataset])}"
#             )

#         for dataset in [
#             "lnqm",
#             "tmqm",
#             "ddec4"
#         ]:
#             print(
#                 f"\n{'=' * 60}\n"
#                 f"Processing {dataset.upper()}\n"
#                 f"{'=' * 60}"
#             )

#             available = dataset_indices[
#                 dataset
#             ]

#             if len(available) < 3:
#                 raise RuntimeError(
#                     f"{dataset.upper()} contains only "
#                     f"{len(available)} test structures."
#                 )

#             selected_indices = random.sample(
#                 available,
#                 3
#             )

#             print(
#                 f"Selected ALL-test-set indices: "
#                 f"{selected_indices}"
#             )

#             for i, idx in enumerate(
#                 selected_indices,
#                 start=1
#             ):
#                 print(
#                     f"\n--- {dataset.upper()} "
#                     f"{i}/3 ---"
#                 )

#                 graph = test_data[idx]

#                 data = to_batch(
#                     [graph]
#                 ).to(device)

#                 wrapper = WrapperModel(
#                     model=model,
#                     data=data,
#                     task_type=args.task
#                 )

#                 with torch.no_grad():
#                     original_output = wrapper(
#                         data.x,
#                         data.edge_index,
#                         data.edge_attr,
#                         data.pos
#                     )

#                 print(
#                     "Original prediction:",
#                     original_output
#                 )

#                 print(
#                     "Original prediction shape:",
#                     original_output.shape
#                 )

#                 explanation = explain(
#                     data=data,
#                     model=model,
#                     task_type=args.task
#                 )

#                 print(explanation)

#                 if explanation.node_mask is None:
#                     raise RuntimeError(
#                         "GNNExplainer did not produce a node mask."
#                     )

#                 raw_attribution = (
#                     explanation.node_mask
#                     .view(-1)
#                     .detach()
#                     .cpu()
#                 )

#                 attribution = normalize_scores(
#                     raw_attribution
#                 )

#                 print(
#                     "\nRaw attribution min:",
#                     raw_attribution.min().item()
#                 )

#                 print(
#                     "Raw attribution max:",
#                     raw_attribution.max().item()
#                 )

#                 print(
#                     "Raw attribution mean:",
#                     raw_attribution.mean().item()
#                 )

#                 print(
#                     "Normalized attribution min:",
#                     attribution.min().item()
#                 )

#                 print(
#                     "Normalized attribution max:",
#                     attribution.max().item()
#                 )

#                 print_top_atoms(
#                     graph,
#                     attribution,
#                     top_k=10
#                 )

#                 output_dir = os.path.join(
#                     cfg["paths"]["outdir"],
#                     "gnnexplainer",
#                     dataset
#                 )

#                 os.makedirs(
#                     output_dir,
#                     exist_ok=True
#                 )

#                 graph_id = str(
#                     graph.id.item()
#                     if torch.is_tensor(graph.id)
#                     else graph.id
#                 )

#                 output_path = os.path.join(
#                     output_dir,
#                     f"gnnexplainer_{args.task}_{graph_id}.png"
#                 )

#                 create_figure(
#                     graph=graph,
#                     attribution=attribution,
#                     output_path=output_path,
#                     task_type=args.task,
#                     cmap_name=args.cmap
#                 )

#                 print(
#                     f"\nSaved visualization: "
#                     f"{output_path}"
#                 )

#     else:
#         test_data = load_dataset(
#             cfg,
#             split="test",
#             dataset=args.dataset
#         )

#         if len(test_data) < 3:
#             raise RuntimeError(
#                 f"{args.dataset.upper()} contains only "
#                 f"{len(test_data)} test structures."
#             )

#         selected_indices = random.sample(
#             range(len(test_data)),
#             3
#         )

#         print(
#             f"\n{'=' * 60}\n"
#             f"Processing {args.dataset.upper()}\n"
#             f"{'=' * 60}"
#         )

#         print(
#             f"Selected indices: "
#             f"{selected_indices}"
#         )

#         for i, idx in enumerate(
#             selected_indices,
#             start=1
#         ):
#             print(
#                 f"\n--- {args.dataset.upper()} "
#                 f"{i}/3 ---"
#             )

#             graph = test_data[idx]

#             data = to_batch(
#                 [graph]
#             ).to(device)

#             wrapper = WrapperModel(
#                 model=model,
#                 data=data,
#                 task_type=args.task
#             )

#             with torch.no_grad():
#                 original_output = wrapper(
#                     data.x,
#                     data.edge_index,
#                     data.edge_attr,
#                     data.pos
#                 )

#             print(
#                 "Original prediction:",
#                 original_output
#             )

#             print(
#                 "Original prediction shape:",
#                 original_output.shape
#             )

#             explanation = explain(
#                 data=data,
#                 model=model,
#                 task_type=args.task
#             )

#             print(explanation)

#             if explanation.node_mask is None:
#                 raise RuntimeError(
#                     "GNNExplainer did not produce a node mask."
#                 )

#             raw_attribution = (
#                 explanation.node_mask
#                 .view(-1)
#                 .detach()
#                 .cpu()
#             )

#             attribution = normalize_scores(
#                 raw_attribution
#             )

#             print(
#                 "\nRaw attribution min:",
#                 raw_attribution.min().item()
#             )

#             print(
#                 "Raw attribution max:",
#                 raw_attribution.max().item()
#             )

#             print(
#                 "Raw attribution mean:",
#                 raw_attribution.mean().item()
#             )

#             print(
#                 "Normalized attribution min:",
#                 attribution.min().item()
#             )

#             print(
#                 "Normalized attribution max:",
#                 attribution.max().item()
#             )

#             print_top_atoms(
#                 graph,
#                 attribution,
#                 top_k=10
#             )

#             output_dir = os.path.join(
#                 cfg["paths"]["outdir"],
#                 "gnnexplainer",
#                 args.dataset
#             )

#             os.makedirs(
#                 output_dir,
#                 exist_ok=True
#             )

#             graph_id = str(
#                 graph.id.item()
#                 if torch.is_tensor(graph.id)
#                 else graph.id
#             )

#             output_path = os.path.join(
#                 output_dir,
#                 f"gnnexplainer_{args.task}_{graph_id}.png"
#             )

#             create_figure(
#                 graph=graph,
#                 attribution=attribution,
#                 output_path=output_path,
#                 task_type=args.task,
#                 cmap_name=args.cmap
#             )

#             print(
#                 f"\nSaved visualization: "
#                 f"{output_path}"
#             )


# if __name__ == "__main__":
#     main()
import argparse
import io
import os
import random
import sys

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(ROOT, ".."))

sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "models"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "preprocess"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "experiments"))

from utils import (
    load_model,
    load_config,
    get_device,
    load_dataset,
    to_batch,
    get_dataset_id,
)

from all_preprocess_stratify import BaseGraphDataset

from torch_geometric.explain import Explainer
from torch_geometric.explain.algorithm import GNNExplainer

from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem import rdDepictor

from PIL import Image, ImageDraw

import matplotlib

matplotlib.use("Agg")

import matplotlib.colorbar
import matplotlib.colors
import matplotlib.pyplot as plt


class WrapperModel(torch.nn.Module):

    def __init__(
        self,
        model,
        data,
        task_type="charge",
    ):
        super().__init__()

        self.model = model
        self.task_type = task_type
        self.data = data

    def forward(
        self,
        x,
        edge_index,
        edge_attr,
        pos,
    ):
        data = self.data.clone()

        data.x = x
        data.edge_index = edge_index
        data.edge_attr = edge_attr
        data.pos = pos

        predicted_charges, predicted_dipole, predicted_mbo = self.model(
            data
        )

        dataset_id = get_dataset_id(data)

        if self.task_type == "charge":

            target_mask = torch.zeros(
                data.x.size(0),
                dtype=torch.bool,
                device=data.x.device,
            )

            if dataset_id == 0:

                z = data.z.int()

                target_mask = (
                    (z >= 57)
                    & (z <= 71)
                )

            elif dataset_id == 1:

                z = data.z.int()

                target_mask = (
                    ((z >= 21) & (z <= 30))
                    | ((z >= 39) & (z <= 48))
                    | ((z >= 72) & (z <= 80))
                    | ((z >= 104) & (z <= 112))
                )

            elif dataset_id == 2:

                target_mask[:] = True

            if not target_mask.any():
                raise RuntimeError(
                    "No valid target atom found for charge attribution."
                )

            return predicted_charges[
                target_mask
            ][0].view(1)

        elif self.task_type == "mbo":

            src, dst = data.edge_index

            if dataset_id in (0, 1):

                target_mask = torch.zeros(
                    data.x.size(0),
                    dtype=torch.bool,
                    device=data.x.device,
                )

                if dataset_id == 0:

                    z = data.z.int()

                    target_mask = (
                        (z >= 57)
                        & (z <= 71)
                    )

                elif dataset_id == 1:

                    z = data.z.int()

                    target_mask = (
                        ((z >= 21) & (z <= 30))
                        | ((z >= 39) & (z <= 48))
                        | ((z >= 72) & (z <= 80))
                        | ((z >= 104) & (z <= 112))
                    )

                target_indices = torch.where(
                    target_mask
                )[0]

                if target_indices.numel() == 0:
                    raise RuntimeError(
                        "No valid metal center found for MBO attribution."
                    )

                target_idx = target_indices[0]

                edge_mask = (
                    (src == target_idx)
                    | (dst == target_idx)
                )

            elif dataset_id == 2:

                edge_mask = torch.ones(
                    src.size(0),
                    dtype=torch.bool,
                    device=src.device,
                )

            else:

                raise ValueError(
                    f"Unknown dataset id: {dataset_id}"
                )

            selected_mbo = predicted_mbo[
                edge_mask
            ].view(-1)

            if selected_mbo.numel() == 0:
                raise RuntimeError(
                    "No valid edges found for MBO attribution."
                )

            return selected_mbo.mean().view(1)

        elif self.task_type == "dipole":

            return predicted_dipole[
                0,
                0
            ].view(1)

        else:

            raise ValueError(
                f"Unknown task type: {self.task_type}"
            )


def get_dataset_name(graph):

    dataset_id = get_dataset_id(
        graph
    )

    return {
        0: "lnqm",
        1: "tmqm",
        2: "ddec4",
    }[dataset_id]


def explain(
    data,
    model,
    task_type="charge",
):

    wrapper = WrapperModel(
        model=model,
        data=data,
        task_type=task_type,
    )

    explainer = Explainer(
        model=wrapper,
        algorithm=GNNExplainer(
            epochs=50,
            lr=0.01,
        ),
        explanation_type="model",
        node_mask_type="object",
        edge_mask_type=None,
        model_config=dict(
            mode="regression",
            task_level="graph",
            return_type="raw",
        ),
    )

    explanation = explainer(
        x=data.x,
        edge_index=data.edge_index,
        edge_attr=data.edge_attr,
        pos=data.pos,
    )

    return explanation


def normalize_scores(scores):

    scores = (
        scores
        .detach()
        .cpu()
        .float()
    )

    if scores.numel() == 0:
        return scores

    min_value = scores.min()
    max_value = scores.max()

    if max_value <= min_value:
        return torch.zeros_like(
            scores
        )

    scores = scores - min_value
    scores = scores / (
        max_value - min_value
    )

    return scores


def visualization_scores(scores):

    scores = scores.clone()

    scores = torch.sqrt(
        scores
    )

    if scores.max() > 0:
        scores = scores / scores.max()

    return scores


def print_top_atoms(
    graph,
    scores,
    top_k=10,
):

    top_k = min(
        top_k,
        scores.numel(),
    )

    top_indices = torch.argsort(
        scores,
        descending=True,
    )[:top_k]

    print(
        f"\nTop {top_k} atoms:"
    )

    for atom_idx in top_indices:

        atom_idx = int(
            atom_idx
        )

        atomic_number = int(
            graph.z[
                atom_idx
            ]
            .detach()
            .cpu()
            .item()
        )

        score = float(
            scores[
                atom_idx
            ]
        )

        print(
            f"Atom {atom_idx}: "
            f"Z={atomic_number}, "
            f"Attribution={score:.6f}"
        )


def get_covalent_radius(
    atomic_number,
):

    radii = {
        1: 0.31,
        5: 0.84,
        6: 0.76,
        7: 0.71,
        8: 0.66,
        9: 0.57,
        14: 1.11,
        15: 1.07,
        16: 1.05,
        17: 1.02,
        35: 1.20,
        53: 1.39,
        56: 1.96,
        57: 1.87,
        58: 1.81,
        59: 1.82,
        60: 1.82,
        61: 1.81,
        62: 1.81,
        63: 1.81,
        64: 1.80,
        65: 1.79,
        66: 1.78,
        67: 1.77,
        68: 1.77,
        69: 1.76,
        70: 1.75,
        71: 1.73,
        72: 1.70,
        73: 1.62,
        74: 1.53,
        75: 1.52,
        76: 1.49,
        77: 1.47,
        78: 1.39,
        79: 1.36,
        80: 1.32,
        81: 1.45,
        82: 1.46,
        83: 1.48,
        84: 1.40,
        88: 2.21,
    }

    return radii.get(
        int(atomic_number),
        0.77,
    )


def get_bond_type(
    bond_order,
):

    if bond_order >= 2.5:
        return Chem.BondType.TRIPLE

    if bond_order >= 1.5:
        return Chem.BondType.DOUBLE

    return Chem.BondType.SINGLE


def normalize_positions(
    positions,
):

    positions = positions.clone().float()

    distances = torch.cdist(
        positions,
        positions,
    )

    distances = distances[
        distances > 0
    ]

    if distances.numel() == 0:
        return positions

    median_distance = float(
        distances.median()
    )

    if median_distance > 2.5:
        positions = (
            positions
            * 0.529177210903
        )

    return positions


def create_molecule(
    graph,
):

    atomic_numbers = (
        graph.z
        .detach()
        .cpu()
        .long()
        .tolist()
    )

    positions = normalize_positions(
        graph.pos.detach()
        .cpu()
        .float()
    )

    num_atoms = len(
        atomic_numbers
    )

    mol = Chem.RWMol()

    for atomic_number in atomic_numbers:

        mol.AddAtom(
            Chem.Atom(
                int(atomic_number)
            )
        )

    conformer = Chem.Conformer(
        num_atoms
    )

    for i in range(num_atoms):

        x = float(
            positions[i, 0]
        )

        y = float(
            positions[i, 1]
        )

        z = float(
            positions[i, 2]
        )

        conformer.SetAtomPosition(
            i,
            (
                x,
                y,
                z,
            ),
        )

    mol.AddConformer(
        conformer,
        assignId=True,
    )

    distances = torch.cdist(
        positions,
        positions,
    )

    candidate_bonds = []

    for i in range(num_atoms):

        for j in range(
            i + 1,
            num_atoms,
        ):

            distance = float(
                distances[i, j]
            )

            if distance <= 0.35:
                continue

            ri = get_covalent_radius(
                atomic_numbers[i]
            )

            rj = get_covalent_radius(
                atomic_numbers[j]
            )

            cutoff = (
                ri + rj
            ) * 1.15

            if (
                atomic_numbers[i] == 1
                or atomic_numbers[j] == 1
            ):
                cutoff = (
                    ri + rj
                ) * 1.20

            if distance <= cutoff:

                candidate_bonds.append(
                    (
                        i,
                        j,
                        distance,
                    )
                )

    candidate_bonds.sort(
        key=lambda x: x[2]
    )

    degrees = [
        0
        for _ in range(num_atoms)
    ]

    max_degree = []

    for atomic_number in atomic_numbers:

        if atomic_number == 1:
            max_degree.append(1)

        elif atomic_number == 6:
            max_degree.append(4)

        elif atomic_number == 7:
            max_degree.append(4)

        elif atomic_number == 8:
            max_degree.append(2)

        elif atomic_number == 9:
            max_degree.append(1)

        elif atomic_number in (17, 35, 53):
            max_degree.append(1)

        else:
            max_degree.append(12)

    for i, j, distance in candidate_bonds:

        if (
            degrees[i]
            >= max_degree[i]
        ):
            continue

        if (
            degrees[j]
            >= max_degree[j]
        ):
            continue

        try:

            mol.AddBond(
                i,
                j,
                Chem.BondType.SINGLE,
            )

            degrees[i] += 1
            degrees[j] += 1

        except RuntimeError:
            continue

    mol = mol.GetMol()

    try:

        Chem.SanitizeMol(
            mol,
            catchErrors=True,
        )

    except Exception:
        pass

    try:

        rdDepictor.Compute2DCoords(
            mol
        )

    except Exception:
        pass

    return mol


def draw_original_molecule(
    mol,
    width,
    height,
):

    drawer = rdMolDraw2D.MolDraw2DCairo(
        int(width),
        int(height),
    )

    options = drawer.drawOptions()

    options.addAtomIndices = False
    options.bondLineWidth = 2.0

    drawer.DrawMolecule(
        mol
    )

    drawer.FinishDrawing()

    return drawer.GetDrawingText()


def draw_structure_attribution(
    mol,
    scores,
    width,
    height,
    cmap_name="viridis",
):

    cmap = matplotlib.colormaps[
        cmap_name
    ]

    highlight_atoms = []
    highlight_colors = {}
    highlight_radii = {}

    for atom_idx, score in enumerate(
        scores.tolist()
    ):

        score = float(
            score
        )

        if score <= 0:
            continue

        highlight_atoms.append(
            atom_idx
        )

        r, g, b, _ = cmap(
            score
        )

        highlight_colors[
            atom_idx
        ] = (
            r,
            g,
            b,
        )

        highlight_radii[
            atom_idx
        ] = (
            0.18
            + 0.38 * score
        )

    drawer = rdMolDraw2D.MolDraw2DCairo(
        int(width),
        int(height),
    )

    drawer.drawOptions().addAtomIndices = False

    drawer.DrawMolecule(
        mol,
        highlightAtoms=highlight_atoms,
        highlightAtomColors=highlight_colors,
        highlightAtomRadii=highlight_radii,
    )

    drawer.FinishDrawing()

    return drawer.GetDrawingText()


def render_colorbar(
    width,
    height,
    cmap_name="viridis",
    label="Normalized attribution",
):

    dpi = 100

    fig_w = width / dpi
    fig_h = height / dpi

    fig, ax = plt.subplots(
        figsize=(
            fig_w,
            fig_h,
        ),
        dpi=dpi,
    )

    cmap = matplotlib.colormaps[
        cmap_name
    ]

    norm = matplotlib.colors.Normalize(
        vmin=0.0,
        vmax=1.0,
    )

    cb = matplotlib.colorbar.ColorbarBase(
        ax,
        cmap=cmap,
        norm=norm,
        orientation="horizontal",
    )

    cb.set_label(
        label
    )

    fig.tight_layout()

    buf = io.BytesIO()

    fig.savefig(
        buf,
        format="png",
        transparent=True,
    )

    plt.close(fig)

    buf.seek(0)

    return buf.read()


def create_figure(
    graph,
    attribution,
    output_path,
    task_type,
    cmap_name="viridis",
):

    width = 1400
    height = 900
    colorbar_height = 120

    mol = create_molecule(
        graph
    )

    original_png = draw_original_molecule(
        mol,
        width,
        height,
    )

    visualization = visualization_scores(
        attribution
    )

    attribution_png = draw_structure_attribution(
        mol,
        visualization,
        width,
        height,
        cmap_name=cmap_name,
    )

    colorbar_png = render_colorbar(
        width,
        colorbar_height,
        cmap_name=cmap_name,
        label=(
            f"{task_type} attribution "
            f"(normalized)"
        ),
    )

    original_img = Image.open(
        io.BytesIO(
            original_png
        )
    ).convert("RGB")

    attribution_img = Image.open(
        io.BytesIO(
            attribution_png
        )
    ).convert("RGB")

    colorbar_img = Image.open(
        io.BytesIO(
            colorbar_png
        )
    ).convert("RGBA")

    total_height = (
        height
        + 100
        + colorbar_height
    )

    final_img = Image.new(
        "RGB",
        (
            width * 2,
            total_height,
        ),
        "white",
    )

    final_img.paste(
        original_img,
        (
            0,
            100,
        ),
    )

    final_img.paste(
        attribution_img,
        (
            width,
            100,
        ),
    )

    final_img.paste(
        colorbar_img,
        (
            width,
            height + 100,
        ),
        colorbar_img,
    )

    draw = ImageDraw.Draw(
        final_img
    )

    draw.text(
        (
            width // 2 - 80,
            35,
        ),
        "Original Molecule",
        fill="black",
    )

    draw.text(
        (
            width
            + width // 2
            - 120,
            35,
        ),
        f"GNNExplainer - {task_type}",
        fill="black",
    )

    final_img.save(
        output_path
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default="all",
        choices=[
            "lnqm",
            "tmqm",
            "ddec4",
            "all",
        ],
    )

    parser.add_argument(
        "--task",
        type=str,
        default="charge",
        choices=[
            "charge",
            "mbo",
            "dipole",
        ],
    )

    parser.add_argument(
        "--cmap",
        type=str,
        default="viridis",
    )

    parser.add_argument(
        "--ckpt",
        type=str,
        default=None,
    )

    args = parser.parse_args()

    cfg = load_config(
        args.config
    )

    device = get_device()

    model = load_model(
        cfg,
        device,
        checkpoint_path=args.ckpt,
    ).to(device)

    model.eval()

    if args.dataset == "all":

        test_data = load_dataset(
            cfg,
            split="test",
            dataset="all",
        )

        dataset_indices = {
            "lnqm": [],
            "tmqm": [],
            "ddec4": [],
        }

        for idx in range(
            len(test_data)
        ):

            dataset_name = get_dataset_name(
                test_data[idx]
            )

            dataset_indices[
                dataset_name
            ].append(idx)

        print(
            "\nTest-set counts:"
        )

        for dataset in [
            "lnqm",
            "tmqm",
            "ddec4",
        ]:

            print(
                f"  {dataset.upper():6s}: "
                f"{len(dataset_indices[dataset])}"
            )

        for dataset in [
            "lnqm",
            "tmqm",
            "ddec4",
        ]:

            available = dataset_indices[
                dataset
            ]

            if len(available) < 3:

                raise RuntimeError(
                    f"{dataset.upper()} contains only "
                    f"{len(available)} test structures."
                )

            selected_indices = random.sample(
                available,
                3,
            )

            for i, idx in enumerate(
                selected_indices,
                start=1,
            ):

                print(
                    f"\n--- {dataset.upper()} "
                    f"{i}/3 ---"
                )

                graph = test_data[idx]

                data = to_batch(
                    [graph]
                ).to(device)

                wrapper = WrapperModel(
                    model=model,
                    data=data,
                    task_type=args.task,
                )

                with torch.no_grad():

                    original_output = wrapper(
                        data.x,
                        data.edge_index,
                        data.edge_attr,
                        data.pos,
                    )

                print(
                    "Original prediction:",
                    original_output,
                )

                explanation = explain(
                    data=data,
                    model=model,
                    task_type=args.task,
                )

                if explanation.node_mask is None:

                    raise RuntimeError(
                        "GNNExplainer did not produce a node mask."
                    )

                raw_attribution = (
                    explanation.node_mask
                    .view(-1)
                    .detach()
                    .cpu()
                )

                attribution = normalize_scores(
                    raw_attribution
                )

                print_top_atoms(
                    graph,
                    attribution,
                    top_k=10,
                )

                output_dir = os.path.join(
                    cfg["paths"]["outdir"],
                    "gnnexplainer",
                    dataset,
                )

                os.makedirs(
                    output_dir,
                    exist_ok=True,
                )

                graph_id = str(
                    graph.id.item()
                    if torch.is_tensor(
                        graph.id
                    )
                    else graph.id
                )

                output_path = os.path.join(
                    output_dir,
                    f"gnnexplainer_{args.task}_{graph_id}.png",
                )

                create_figure(
                    graph=graph,
                    attribution=attribution,
                    output_path=output_path,
                    task_type=args.task,
                    cmap_name=args.cmap,
                )

                print(
                    f"Saved visualization: "
                    f"{output_path}"
                )

    else:

        test_data = load_dataset(
            cfg,
            split="test",
            dataset=args.dataset,
        )

        if len(test_data) < 3:

            raise RuntimeError(
                f"{args.dataset.upper()} contains only "
                f"{len(test_data)} test structures."
            )

        selected_indices = random.sample(
            range(len(test_data)),
            3,
        )

        for i, idx in enumerate(
            selected_indices,
            start=1,
        ):

            print(
                f"\n--- {args.dataset.upper()} "
                f"{i}/3 ---"
            )

            graph = test_data[idx]

            data = to_batch(
                [graph]
            ).to(device)

            wrapper = WrapperModel(
                model=model,
                data=data,
                task_type=args.task,
            )

            with torch.no_grad():

                original_output = wrapper(
                    data.x,
                    data.edge_index,
                    data.edge_attr,
                    data.pos,
                )

            print(
                "Original prediction:",
                original_output,
            )

            explanation = explain(
                data=data,
                model=model,
                task_type=args.task,
            )

            if explanation.node_mask is None:

                raise RuntimeError(
                    "GNNExplainer did not produce a node mask."
                )

            raw_attribution = (
                explanation.node_mask
                .view(-1)
                .detach()
                .cpu()
            )

            attribution = normalize_scores(
                raw_attribution
            )

            print_top_atoms(
                graph,
                attribution,
                top_k=10,
            )

            output_dir = os.path.join(
                cfg["paths"]["outdir"],
                "gnnexplainer",
                args.dataset,
            )

            os.makedirs(
                output_dir,
                exist_ok=True,
            )

            graph_id = str(
                graph.id.item()
                if torch.is_tensor(
                    graph.id
                )
                else graph.id
            )

            output_path = os.path.join(
                output_dir,
                f"gnnexplainer_{args.task}_{graph_id}.png",
            )

            create_figure(
                graph=graph,
                attribution=attribution,
                output_path=output_path,
                task_type=args.task,
                cmap_name=args.cmap,
            )

            print(
                f"Saved visualization: "
                f"{output_path}"
            )


if __name__ == "__main__":
    main()