"""MACE-style interaction block (Batatia et al., 2022) for radial_mace_model.py.

Eq. 8  : A_i   = sum_j  R(r_ij) Y(r_ij) (x) W h_j        (edge TP once, sum-pooled)
Eq. 10 : B_nu  = A^{(x) nu}  (built on NODES, channel-wise)
Eq. 11 : m_i   = sum_nu Linear_nu(B_nu)
Eq. 12 : h_new = Linear(m_i) + Linear_skip(h_i)           (no gate / nonlinearity)

NOTE: untested draft. Product basis is built with iterated channel-wise
products rather than the symmetrised generalized-CG basis of the paper
(same span, some redundant paths).
"""
import torch
from torch import nn
from e3nn import o3
from e3nn.o3 import Irreps, Linear, TensorProduct
try:
    from torch_scatter import scatter_add
except ImportError:
    from torch_geometric.utils import scatter

    def scatter_add(src, index, dim=0, dim_size=None):
        return scatter(src, index, dim=dim, dim_size=dim_size, reduce="sum")


def _channelwise_tp(irreps_a, irreps_b, irreps_out, mode, shared):
    """All allowed paths. mode 'uvu' (b has mul 1) or 'uuu' (equal muls)."""
    irreps_a, irreps_b, irreps_out = Irreps(irreps_a), Irreps(irreps_b), Irreps(irreps_out)
    instr = []
    for i, (_, ir1) in enumerate(irreps_a):
        for j, (_, ir2) in enumerate(irreps_b):
            for ir_o in ir1 * ir2:
                if ir_o in [ir for _, ir in irreps_out]:
                    k = [ir for _, ir in irreps_out].index(ir_o)
                    instr.append((i, j, k, mode, True))
    return TensorProduct(
        irreps_a, irreps_b, irreps_out, instr,
        shared_weights=shared, internal_weights=shared,
    )


class MACEBlock(nn.Module):
    def __init__(
        self,
        irreps_hidden,
        num_edge_features=5,
        lmax=3,
        channels=64,
        correlation=3,
        num_rbf=8,
        r_max=5.0,
        avg_neighbors=10.0,
        use_ln_mask=False,
        add_en_vector_bias=True,
    ):
        super().__init__()
        irreps_hidden = Irreps(irreps_hidden)
        self.irreps_sh = Irreps.spherical_harmonics(lmax)
        # uniform channel count per l, parity (-1)^l -> required for 'uuu' products
        self.irreps_mace = Irreps([(channels, (l, (-1) ** l)) for l in range(lmax + 1)])
        self.correlation = correlation
        self.r_max = r_max
        self.avg_neighbors = avg_neighbors
        self.use_ln_mask = use_ln_mask
        # layout of irreps_mace: l=0 -> [0, C), l=1 -> [C, 4C), l>=2 -> [4C, ...)
        self.l1_slice = slice(channels, 4 * channels) if lmax >= 1 else None
        self.l2_start = 4 * channels if lmax >= 2 else None
        self.vector_bias_layer = (
            Linear(Irreps("1x1o"), Irreps(f"{channels}x1o"))
            if add_en_vector_bias and lmax >= 1
            else None
        )

        # eq. 8: channel mixing of h_j, then edge tensor product
        self.up = Linear(irreps_hidden, self.irreps_mace)
        self.edge_tp = _channelwise_tp(
            self.irreps_mace, self.irreps_sh, self.irreps_mace, "uvu", shared=False
        )
        self.register_buffer("rbf_centers", torch.linspace(0.0, r_max, num_rbf))
        spacing = r_max / max(num_rbf - 1, 1)
        self.register_buffer("rbf_coeff", torch.tensor(-0.5 / spacing**2))
        self.radial_mlp = nn.Sequential(
            nn.Linear(num_rbf + num_edge_features, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, self.edge_tp.weight_numel),
        )

        # eq. 10: node-level products  B_2 = A(x)A, B_3 = B_2(x)A, ...
        self.products = nn.ModuleList(
            [
                _channelwise_tp(self.irreps_mace, self.irreps_mace, self.irreps_mace, "uuu", shared=True)
                for _ in range(correlation - 1)
            ]
        )
        # eq. 11: one linear map per correlation order -> hidden irreps
        self.mix = nn.ModuleList(
            [Linear(self.irreps_mace, irreps_hidden) for _ in range(correlation)]
        )
        # eq. 12: residual
        self.skip = Linear(irreps_hidden, irreps_hidden)

    def _rbf(self, d):
        return torch.exp(self.rbf_coeff * (d - self.rbf_centers.view(1, -1)) ** 2)

    def _cutoff(self, d):
        x = (d / self.r_max).clamp(max=1.0)
        return 0.5 * (torch.cos(torch.pi * x) + 1.0)

    def forward(self, x, edge_index, edge_attr, pos, is_ln=None):
        src, dst = edge_index
        rel = pos[dst] - pos[src]
        dist = rel.norm(dim=-1, keepdim=True)
        sh = o3.spherical_harmonics(
            self.irreps_sh, rel / (dist + 1e-8), normalize=True, normalization="component"
        )
        w = self.radial_mlp(torch.cat([self._rbf(dist), edge_attr], dim=-1))

        h_up = self.up(x)
        msg = self.edge_tp(h_up[src], sh, w) * self._cutoff(dist)
        if self.vector_bias_layer is not None:
            edge_hat = rel / (dist + 1e-8)
            bias = self.vector_bias_layer(edge_attr[:, [-1]] * edge_hat)
            msg = torch.cat(
                [msg[:, : self.l1_slice.start],
                 msg[:, self.l1_slice] + bias,
                 msg[:, self.l1_slice.stop:]],
                dim=-1,
            )
        if self.use_ln_mask and is_ln is not None and self.l2_start is not None:
            mask = is_ln[dst].view(-1, 1).to(msg.dtype)
            msg = torch.cat(
                [msg[:, : self.l2_start], msg[:, self.l2_start:] * mask], dim=-1
            )

        # SUM pooling (keeps neighbour-count information), constant normalisation
        A = scatter_add(msg, dst, dim=0, dim_size=x.size(0)) / self.avg_neighbors

        B = A
        m = self.mix[0](B)
        for nu, prod in enumerate(self.products, start=1):
            B = prod(B, A)
            m = m + self.mix[nu](B)

        return m + self.skip(x)