import torch
from torch import nn
from e3nn import o3
from e3nn.o3 import Irreps, FullyConnectedTensorProduct, Linear
try:
    from torch_scatter import scatter_mean, scatter_add
except ImportError:
    from torch_geometric.utils import scatter

    def scatter_add(src, index, dim=0, dim_size=None):
        return scatter(src, index, dim=dim, dim_size=dim_size, reduce="sum")

    def scatter_mean(src, index, dim=0, dim_size=None):
        return scatter(src, index, dim=dim, dim_size=dim_size, reduce="mean")

from e3nn.nn import Gate

try:
    from .mace_block import MACEBlock
except ImportError:
    from mace_block import MACEBlock  # must live next to this file (models/)


class EquivariantCorrelation(nn.Module):

    def __init__(self, irreps_in, irreps_out):
        super().__init__()
        self.irreps_in = Irreps(irreps_in)
        self.irreps_out = Irreps(irreps_out)

        self.tp = FullyConnectedTensorProduct(
            self.irreps_in,
            self.irreps_in,
            self.irreps_out,
            shared_weights=True,
        )

    def forward(self, x, y):
        return self.tp(x, y)


class E3NNConv(nn.Module):
    def __init__(
        self,
        irreps_in,
        irreps_out,
        num_edge_features=5,
        lmax=3,
        num_rbf=16,
        r_max=3.5,
        add_en_vector_bias=True,
        use_ln_mask=False,
    ):
        super().__init__()

        self.irreps_in = Irreps(irreps_in)
        self.irreps_sh = o3.Irreps.spherical_harmonics(lmax=lmax)
        self.irreps_out = Irreps(irreps_out)

        self.num_rbf = num_rbf
        self.r_max = r_max
        self.use_ln_mask = use_ln_mask

        self.tp = FullyConnectedTensorProduct(
            self.irreps_in,
            self.irreps_sh,
            self.irreps_out,
            shared_weights=False,
        )

        centers = torch.linspace(0.0, r_max, num_rbf)
        spacing = r_max / max(num_rbf - 1, 1)
        self.register_buffer("rbf_centers", centers)
        self.register_buffer(
            "rbf_coeff",
            torch.tensor(-0.5 / spacing**2),
        )

        self.radial_mlp = nn.Sequential(
            nn.Linear(num_rbf + num_edge_features, 64),
            nn.SiLU(),
            nn.Linear(64, self.tp.weight_numel),
        )

        # FIX (parity): polar vectors are 1o, not 1e.
        num_target_vectors = self.irreps_out.count("1o")

        self.add_en_vector_bias = add_en_vector_bias
        self.vector_bias_layer = (
            Linear(
                Irreps("1x1o"),
                Irreps(f"{num_target_vectors}x1o"),
            )
            if add_en_vector_bias and num_target_vectors > 0
            else None
        )

    def gaussian_rbf(self, edge_dist):
        diff = edge_dist - self.rbf_centers.view(1, -1)
        return torch.exp(self.rbf_coeff * diff**2)

    def cutoff_fn(self, edge_dist):
        x = (edge_dist / self.r_max).clamp(max=1.0)
        return 0.5 * (torch.cos(torch.pi * x) + 1.0)

    def forward(self, x, edge_index, edge_attr, pos, is_ln=None):
        src, dst = edge_index
        num_nodes = x.size(0)

        rel_pos = pos[dst] - pos[src]
        edge_dist = torch.norm(rel_pos, dim=-1, keepdim=True)
        edge_hat = rel_pos / (edge_dist + 1e-8)

        sh_features = o3.spherical_harmonics(
            self.irreps_sh,
            edge_hat,
            normalize=True,
            normalization="component",
        )

        rbf = self.gaussian_rbf(edge_dist)
        cutoff = self.cutoff_fn(edge_dist)

        tp_weights = self.radial_mlp(
            torch.cat([rbf, edge_attr], dim=-1)
        )

        edge_messages = self.tp(
            x[src],
            sh_features,
            tp_weights,
        )

        edge_messages = edge_messages * cutoff

        if self.add_en_vector_bias and self.vector_bias_layer is not None:
            start = 0
            l1_slice = None

            for mul, ir in self.irreps_out:
                # FIX (parity): 1o instead of 1e
                if ir.l == 1 and ir.p == -1:
                    l1_slice = slice(start, start + mul * ir.dim)
                    break
                start += mul * ir.dim

            if l1_slice is not None:
                edge_messages[:, l1_slice] += self.vector_bias_layer(
                    edge_attr[:, [-1]] * edge_hat
                )

        if self.use_ln_mask and is_ln is not None:
            start = 0

            for mul, ir in self.irreps_out:
                if ir.l >= 2:
                    edge_messages[:, start:] *= is_ln[dst].view(-1, 1).float()
                    break
                start += mul * ir.dim

        return scatter_mean(
            edge_messages,
            dst,
            dim=0,
            dim_size=num_nodes,
        )


def restrict_irreps_to_lmax(irreps, lmax):
    """Drop every irrep with l > lmax and check parity consistency."""
    kept = [(mul, ir) for mul, ir in Irreps(irreps) if ir.l <= lmax]
    for mul, ir in kept:
        if ir.p != (-1) ** ir.l:
            raise ValueError(
                f"Hidden irrep {mul}x{ir} has parity incompatible with the "
                f"spherical harmonics (expected parity {(-1) ** ir.l:+d} for l={ir.l}). "
                f"Use 1o (polar vector) instead of 1e, e.g. "
                f"'128x0e + 64x1o + 32x2e + 32x3o'."
            )
    if not kept:
        raise ValueError(f"No irreps left in '{irreps}' for lmax={lmax}.")
    return Irreps(kept)


class DecoupledE3NNMultiTaskModel(nn.Module):
    def __init__(
        self,
        num_node_features,
        num_edge_features=5,
        num_layers=2,
        irreps_hidden="128x0e + 64x1o + 32x2e + 32x3o",
        lmax=3,
        add_en_vector_bias=True,
        use_ln_mask=False,
        use_film=True,
        use_correlation=True,
        mace_correlation=0,     # 0 = original conv+correlation stack; >=1 = MACE blocks (nu)
        mace_channels=64,
        avg_neighbors=10.0,
    ):
        super().__init__()

        self.num_node_features = num_node_features
        self.use_ln_mask = use_ln_mask
        self.lmax = lmax

        # FIX: flags are now actually honoured (they were hard-coded to True).
        self.use_film = use_film
        self.use_correlation = use_correlation
        self.use_mace = mace_correlation > 0

        self.irreps_in = Irreps(
            f"{num_node_features}x0e"
        )

        # FIX: hidden irreps are tied to lmax (anything with l > lmax is dropped),
        # and parity is validated (vectors must be 1o).
        self.irreps_hidden = restrict_irreps_to_lmax(irreps_hidden, lmax)

        num_scalars = sum(mul for mul, ir in self.irreps_hidden if ir.l == 0 and ir.p == 1)
        non_scalars = [f"{mul}x{ir}" for mul, ir in self.irreps_hidden if ir.l > 0]
        num_gates = sum(mul for mul, ir in self.irreps_hidden if ir.l > 0)
        gate_parts = [f"{num_scalars}x0e", f"{num_gates}x0e"] + non_scalars
        irreps_gate_input = Irreps(" + ".join(gate_parts))

        self.node_embedding = Linear(self.irreps_in, self.irreps_hidden)

        if self.use_mace:
            # MACE-style message passing (Batatia et al. 2022): sum-pooled A-features,
            # node-level products up to correlation order nu, linear mixing + residual.
            self.blocks = nn.ModuleList(
                [
                    MACEBlock(
                        self.irreps_hidden,
                        num_edge_features=num_edge_features,
                        lmax=lmax,
                        channels=mace_channels,
                        correlation=mace_correlation,
                        avg_neighbors=avg_neighbors,
                        use_ln_mask=use_ln_mask,
                        add_en_vector_bias=add_en_vector_bias,
                    )
                    for _ in range(num_layers)
                ]
            )
        else:
            self.convs = nn.ModuleList(
                [
                    E3NNConv(
                        self.irreps_hidden,
                        self.irreps_hidden,
                        num_edge_features=num_edge_features,
                        lmax=lmax,
                        add_en_vector_bias=add_en_vector_bias,
                        use_ln_mask=use_ln_mask,
                    )
                    for _ in range(num_layers)
                ]
            )

            # Correlation modules only exist when used (exact parameter counts in ablations)
            if self.use_correlation:
                self.correlations = nn.ModuleList(
                    [
                        EquivariantCorrelation(
                            self.irreps_hidden,
                            self.irreps_hidden,
                        )
                        for _ in range(num_layers)
                    ]
                )
                self.correlation_gate = nn.Sequential(
                    nn.Linear(num_scalars, 64),
                    nn.SiLU(),
                    nn.Linear(64, num_layers),
                )
            else:
                self.correlations = nn.ModuleList()
                self.correlation_gate = None

            self.correlation_gate_inputs = nn.ModuleList(
                [Linear(self.irreps_hidden, irreps_gate_input) for _ in range(num_layers)]
            )
            self.gates = nn.ModuleList(
                [
                    Gate(
                        Irreps(f"{num_scalars}x0e"),
                        [torch.relu],
                        Irreps(f"{num_gates}x0e"),
                        [torch.sigmoid],
                        Irreps(" + ".join(non_scalars)),
                    )
                    for _ in range(num_layers)
                ]
            )

        self.charge_head = Linear(
            self.irreps_hidden,
            Irreps("1x0e"),
        )

        # FIX (parity): dipole is a polar vector -> 1o
        self.dipole_head = Linear(
            self.irreps_hidden,
            Irreps("1x1o"),
        )

        num_hidden_scalars = self.irreps_hidden.count("0e")

        total_scalar_dim = (
            num_hidden_scalars * 3
            + num_node_features * 3
            + num_edge_features
        )

        self.edge_scalar_dense = nn.Sequential(
            nn.Linear(total_scalar_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
        )

        overlap_dim = sum(
            mul
            for mul, ir in self.irreps_hidden
            if ir.l > 0
        )

        self.mbo_final_head = nn.Linear(
            64 + overlap_dim,
            1,
        )

        self.film_gamma_dim = sum(
            mul
            for mul, _ in self.irreps_hidden
        )

        self.film_beta_dim = sum(
            mul
            for mul, ir in self.irreps_hidden
            if ir.l == 0 and ir.p == 1
        )

        # FiLM modules only exist when used
        if self.use_film:
            self.embedding_layer = nn.Embedding(
                3,
                32,
            )

            self.dataset_film = nn.Sequential(
                nn.Linear(32, 128),
                nn.SiLU(),
                nn.Linear(
                    128,
                    self.film_gamma_dim + self.film_beta_dim,
                ),
            )

            nn.init.zeros_(self.dataset_film[-1].weight)
            nn.init.zeros_(self.dataset_film[-1].bias)

            with torch.no_grad():
                self.dataset_film[-1].bias[
                    : self.film_gamma_dim
                ] = 1.0
        else:
            self.embedding_layer = None
            self.dataset_film = None

        mean = torch.tensor(
            [
                30.0,
                1200.0,
                2.0,
                1.2,
                0.1,
                0.1,
                0.15,
                0.4,
                0.3,
                0.0, 0.0
            ]
        )

        std = torch.tensor(
            [
                25.0,
                1500.0,
                1.0,
                0.5,
                0.2,
                0.3,
                0.65,
                2.2,
                1.5,
                0.0,
                0.0
            ]
        )
        # mean = torch.tensor(
        #     [
        #         4.5927,
        #         58.9030,
        #         2.4599,
        #         0.5562,
        #         0.0908,
        #         2.8653,
        #         1.4447,
        #         12.6222,
        #         0.7838,
        #         0.0, 0.0
        #     ]
        # )

        # std = torch.tensor(
        #     [
        #         6.1490,
        #         355.8785,
        #         0.3501,
        #         0.2337,
        #         0.1431,
        #         1.8759,
        #         0.8839,
        #         1.3997,
        #         1.4363,
        #         0.0,
        #         0.0
        #     ]
        # )

        self.register_buffer("feature_mean", mean)
        self.register_buffer("feature_std", std)

    def apply_film(self, x, gamma_node, beta_node):
        output = torch.zeros_like(x)

        x_start = 0
        gamma_start = 0
        beta_start = 0

        for mul, ir in self.irreps_hidden:
            x_dim = mul * ir.dim

            x_slice = x[
                :,
                x_start:x_start + x_dim,
            ]

            gamma = gamma_node[
                :,
                gamma_start:gamma_start + mul,
            ]

            gamma = gamma.repeat_interleave(
                ir.dim,
                dim=-1,
            )

            output[
                :,
                x_start:x_start + x_dim,
            ] = x_slice * gamma

            if ir.l == 0 and ir.p == 1:
                output[
                    :,
                    x_start:x_start + x_dim,
                ] += beta_node[
                    :,
                    beta_start:beta_start + mul,
                ]

                beta_start += mul

            x_start += x_dim
            gamma_start += mul

        return output

    def forward(self, batch):
        x_raw = batch.x

        if x_raw.dim() == 3 and x_raw.size(-1) == 1:
            x_raw = x_raw.squeeze(-1)

        edge_index = batch.edge_index
        edge_attr = batch.edge_attr
        pos = batch.pos
        batch_idx = batch.batch

        is_ln = None

        if self.use_ln_mask:
            if x_raw.size(1) <= 5:
                raise ValueError(
                    "use_ln_mask=True requires the LN feature at x[:, 5]."
                )
            is_ln = x_raw[:, 5]

        mean = self.feature_mean[
            :self.num_node_features
        ]
        std = self.feature_std[
            :self.num_node_features
        ]

        x_standardized = (
            x_raw - mean
        ) / std

        x = self.node_embedding(
            x_standardized
        )

        if self.use_mace:
            for block in self.blocks:
                x = block(x, edge_index, edge_attr, pos, is_ln=is_ln)
        else:
            correlation = None
            correlation_states = []

            for i, (conv, gate, gate_input) in enumerate(
                zip(self.convs, self.gates, self.correlation_gate_inputs)
            ):
                h = conv(x, edge_index, edge_attr, pos, is_ln=is_ln)

                if self.use_correlation:
                    corr = self.correlations[i]
                    correlation = corr(h, h) if correlation is None else corr(correlation, h)
                    correlation = gate(gate_input(correlation))
                    correlation_states.append(correlation)
                    # x = x + correlation
                    x = correlation

                else:
                    # FIX: Gate expects irreps_gate_input, so project h first (was gate(h) -> crash)
                    x = x + gate(gate_input(h))

            if self.use_correlation:
                scalar_slice = self.irreps_hidden.slices()[0]
                corr_gate_input = correlation_states[-1][
                    :, scalar_slice.start:scalar_slice.stop
                ]
                gates = torch.softmax(
                    self.correlation_gate(corr_gate_input),
                    dim=-1,
                )
                x = torch.sum(
                    torch.stack(correlation_states, dim=0)
                    * gates.transpose(0, 1).unsqueeze(-1),
                    dim=0,
                )

        self.latent_before_film = x

        if self.use_film:
        # if False:
            dataset_type = batch.dataset_type.long()

            dataset_embedding = self.embedding_layer(
                dataset_type
            )

            film_output = self.dataset_film(
                dataset_embedding
            )

            gamma = film_output[
                :,
                :self.film_gamma_dim,
            ]

            beta = film_output[
                :,
                self.film_gamma_dim:,
            ]

            x = self.apply_film(
                x,
                gamma[batch_idx],
                beta[batch_idx],
            )

        self.latent_after_film = x

        predicted_charges = self.charge_head(x)

        total_predicted = scatter_add(
            predicted_charges,
            batch_idx,
            dim=0,
        ).view(-1)

        deviation = (
            total_predicted
            - batch.total_charge.view(-1)
        )

        ones = torch.ones_like(
            batch_idx,
            dtype=predicted_charges.dtype,
        )

        num_atoms = scatter_add(
            ones,
            batch_idx,
            dim=0,
        )

        adjustment = (
            deviation
            / (num_atoms + 1e-8)
        )[batch_idx].unsqueeze(-1)

        predicted_charges = (
            predicted_charges - adjustment
        )

        node_vectors = self.dipole_head(x)

        predicted_dipole = scatter_add(
            node_vectors,
            batch_idx,
            dim=0,
            dim_size=batch.num_graphs,
        )

        slices = self.irreps_hidden.slices()
        scalar_slice = slices[0]

        h_src_scalars = x[
            edge_index[0],
            scalar_slice.start:scalar_slice.stop,
        ]

        h_dst_scalars = x[
            edge_index[1],
            scalar_slice.start:scalar_slice.stop,
        ]

        # Rotation-invariant overlaps for every l>0 block (works for any lmax)
        overlaps = []
        start = 0

        for mul, ir in self.irreps_hidden:
            if ir.l > 0:
                current = slice(start, start + mul * ir.dim)

                t_src = x[edge_index[0], current].view(-1, mul, ir.dim)
                t_dst = x[edge_index[1], current].view(-1, mul, ir.dim)

                overlaps.append(
                    torch.sum(
                        t_src * t_dst,
                        dim=-1,
                    )
                )

            start += mul * ir.dim

        if overlaps:
            tensor_overlap = torch.cat(
                overlaps,
                dim=-1,
            )
        else:
            tensor_overlap = x.new_zeros(
                (edge_index.size(1), 0)
            )

        raw_src = x_standardized[
            edge_index[0]
        ]

        raw_dst = x_standardized[
            edge_index[1]
        ]

        symmetric_scalars = torch.cat(
            [
                h_src_scalars + h_dst_scalars,
                torch.abs(
                    h_src_scalars - h_dst_scalars
                ),
                h_src_scalars * h_dst_scalars,
                raw_src + raw_dst,
                torch.abs(
                    raw_src - raw_dst
                ),
                raw_src * raw_dst,
                edge_attr,
            ],
            dim=-1,
        )

        scalar_features = self.edge_scalar_dense(
            symmetric_scalars
        )

        predicted_mbo = self.mbo_final_head(
            torch.cat(
                [
                    scalar_features,
                    tensor_overlap,
                ],
                dim=-1,
            )
        )

        return (
            predicted_charges,
            predicted_dipole,
            predicted_mbo,
        )


class DecoupledMultiTaskLossAllDataset(nn.Module):

    def __init__(self, task_mode="multitask_weighted", delta=1.0):
        super().__init__()

        self.task_mode = task_mode
        self.l1_loss = nn.L1Loss()
        self.huber_loss = nn.HuberLoss(
            delta=delta
        )
        self.log_vars = nn.Parameter(
            torch.zeros(3)
        )

    def forward(self, pred_charges, pred_dipole, pred_mbo, true_charges, true_dipole, true_bonds, edge_index, batch_index, dataset_type):
        dataset_type = dataset_type.long()

        lnqm_mask = dataset_type == 0
        mbo_mask = (
            (dataset_type == 0)
            | (dataset_type == 1)
        )

        charge_loss = self.l1_loss(
            pred_charges.view(-1),
            true_charges.view(-1),
        )

        dipole_loss = pred_dipole.sum() * 0.0

        if lnqm_mask.any():
            dipole_loss = self.l1_loss(
                pred_dipole[lnqm_mask].view(-1, 3),
                true_dipole[lnqm_mask].view(-1, 3),
            )

        mbo_loss = pred_mbo.sum() * 0.0

        if mbo_mask.any():
            edge_graph = batch_index[
                edge_index[0]
            ]

            edge_mask = (
                mbo_mask[edge_graph]
                & (edge_index[0] < edge_index[1])
            )

            if edge_mask.any():
                mbo_loss = self.huber_loss(
                    pred_mbo[edge_mask].view(-1),
                    true_bonds[edge_mask].view(-1),
                )

        if self.task_mode == "multitask_weighted":
            total_loss = (
                torch.exp(-self.log_vars[0])
                * charge_loss
                + self.log_vars[0]
            )

            if lnqm_mask.any():
                total_loss += (
                    torch.exp(-self.log_vars[1])
                    * dipole_loss
                    + self.log_vars[1]
                )

            if mbo_mask.any():
                total_loss += (
                    torch.exp(-self.log_vars[2])
                    * mbo_loss
                    + self.log_vars[2]
                )

        elif self.task_mode == "multitask_unweighted":
            total_loss = (
                charge_loss
                + dipole_loss
                + mbo_loss
            )

        elif self.task_mode == "charge":
            total_loss = charge_loss

        elif self.task_mode == "dipole":
            total_loss = dipole_loss

        elif self.task_mode == "mbo":
            total_loss = mbo_loss

        else:
            raise ValueError(
                f"Unknown task_mode '{self.task_mode}'."
            )

        return (
            total_loss,
            charge_loss,
            dipole_loss,
            mbo_loss,
        )


class DecoupledMultiTaskLoss(nn.Module):

    VALID_TASK_MODES = {
        "multitask_weighted",
        "multitask_unweighted",
        "charge",
        "dipole",
        "mbo",
    }

    def __init__(self, task_mode="multitask_weighted", delta=1.0):
        super().__init__()

        if task_mode not in self.VALID_TASK_MODES:
            raise ValueError(
                f"Unknown task_mode '{task_mode}'."
            )

        self.task_mode = task_mode
        self.l1_loss = nn.L1Loss()
        self.huber_loss = nn.HuberLoss(
            delta=delta
        )
        self.log_vars = nn.Parameter(
            torch.zeros(3)
        )

    def forward(self, pred_charges, pred_dipole, pred_mbo, true_charges, true_dipole, true_bonds, edge_index):
        charge_loss = self.l1_loss(
            pred_charges.view(-1),
            true_charges.view(-1),
        )

        dipole_loss = self.l1_loss(
            pred_dipole,
            true_dipole.view(-1, 3),
        )

        undirected = (
            edge_index[0] < edge_index[1]
        )

        mbo_loss = self.huber_loss(
            pred_mbo.view(-1)[undirected],
            true_bonds.view(-1)[undirected],
        )

        losses = [
            charge_loss,
            dipole_loss,
            mbo_loss,
        ]

        if self.task_mode == "multitask_weighted":
            total_loss = sum(
                torch.exp(-self.log_vars[i])
                * loss
                + self.log_vars[i]
                for i, loss in enumerate(losses)
            )

        elif self.task_mode == "multitask_unweighted":
            total_loss = sum(losses)

        elif self.task_mode == "charge":
            total_loss = charge_loss

        elif self.task_mode == "dipole":
            total_loss = dipole_loss

        elif self.task_mode == "mbo":
            total_loss = mbo_loss

        else:
            raise ValueError(
                f"Unknown task_mode '{self.task_mode}'."
            )

        return (
            total_loss,
            charge_loss,
            dipole_loss,
            mbo_loss,
        )