import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.nn as pyg_nn
from torch_geometric.data import Data
from torch_geometric.nn import global_max_pool as gmp
import numpy as np
from torch_geometric.utils import softmax
from torch_scatter import scatter_add  # 导入 scatter_add
from torch_geometric.utils import softmax  # 导入 softmax
from torch_scatter import scatter_add  # 导入 scatter_add
import math


# class KAN_linear(nn.Module):
#     def __init__(self, inputdim, outdim, gridsize, addbias=False):
#         super(KAN_linear, self).__init__()
#         self.gridsize = gridsize
#         self.addbias = addbias
#         self.inputdim = inputdim
#         self.outdim = outdim
#
#         self.fouriercoeffs = nn.Parameter(torch.randn(2, outdim, inputdim, gridsize) /
#                                           (np.sqrt(inputdim) * np.sqrt(self.gridsize)))
#         if self.addbias:
#             self.bias = nn.Parameter(torch.zeros(1, outdim))
#
#     def forward(self, x):
#         xshp = x.shape
#         outshape = xshp[0:-1] + (self.outdim,)
#         x = x.view(-1, self.inputdim)
#         k = torch.reshape(torch.arange(1, self.gridsize + 1, device=x.device), (1, 1, 1, self.gridsize))
#         xrshp = x.view(x.shape[0], 1, x.shape[1], 1)
#         c = torch.cos(k * xrshp)
#         s = torch.sin(k * xrshp)
#
#         c = torch.reshape(c, (1, x.shape[0], x.shape[1], self.gridsize))
#         s = torch.reshape(s, (1, x.shape[0], x.shape[1], self.gridsize))
#         # 修改后
#         c_s = torch.cat([c, s], axis=0)  # 合并 c 和 s
#         # 调整 c_s 的形状以匹配 self.fouriercoeffs
#         c_s = c_s.permute(1, 0, 2, 3)  # 将 batch_size 维度移到第 0 维
#         # 扩展 self.fouriercoeffs 以匹配 c_s 的形状
#         fouriercoeffs_expanded = self.fouriercoeffs.unsqueeze(0)  # 添加 batch 维度
#         y = torch.sum(c_s * fouriercoeffs_expanded, dim=(1, 2, 3))  # 使用逐元素乘法和求和
#         if self.addbias:
#             y += self.bias
#
#         y = y.view(outshape)
#         return y


class KANLinear(torch.nn.Module):
    def __init__(
            self,
            in_features,
            out_features,
            grid_size=3,
            spline_order=3,
            scale_noise=0.1,
            scale_base=1.0,
            scale_spline=1.0,
            enable_standalone_scale_spline=True,
            base_activation=torch.nn.SiLU,
            grid_eps=0.02,
            grid_range=[-1, 1],
    ):
        super(KANLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = (
            (
                    torch.arange(-spline_order, grid_size + spline_order + 1) * h
                    + grid_range[0]
            )
            .expand(in_features, -1)
            .contiguous()
        )
        self.register_buffer("grid", grid)

        self.base_weight = torch.nn.Parameter(torch.Tensor(out_features, in_features))
        self.spline_weight = torch.nn.Parameter(
            torch.Tensor(out_features, in_features, grid_size + spline_order)
        )
        if enable_standalone_scale_spline:
            self.spline_scaler = torch.nn.Parameter(
                torch.Tensor(out_features, in_features)
            )

        self.scale_noise = scale_noise
        self.scale_base = scale_base
        self.scale_spline = scale_spline
        self.enable_standalone_scale_spline = enable_standalone_scale_spline
        self.base_activation = base_activation()
        self.grid_eps = grid_eps

        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * self.scale_base)
        with torch.no_grad():
            noise = (
                    (
                            torch.rand(self.grid_size + 1, self.in_features, self.out_features)
                            - 1 / 2
                    )
                    * self.scale_noise
                    / self.grid_size
            )
            self.spline_weight.data.copy_(
                (self.scale_spline if not self.enable_standalone_scale_spline else 1.0)
                * self.curve2coeff(
                    self.grid.T[self.spline_order: -self.spline_order],
                    noise,
                )
            )
            if self.enable_standalone_scale_spline:
                # torch.nn.init.constant_(self.spline_scaler, self.scale_spline)
                torch.nn.init.kaiming_uniform_(self.spline_scaler, a=math.sqrt(5) * self.scale_spline)

    def b_splines(self, x: torch.Tensor):
        """
        Compute the B-spline bases for the given input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).

        Returns:
            torch.Tensor: B-spline bases tensor of shape (batch_size, in_features, grid_size + spline_order).
        """
        assert x.dim() == 2 and x.size(1) == self.in_features

        grid: torch.Tensor = (
            self.grid
        )  # (in_features, grid_size + 2 * spline_order + 1)
        x = x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            bases = (
                            (x - grid[:, : -(k + 1)])
                            / (grid[:, k:-1] - grid[:, : -(k + 1)])
                            * bases[:, :, :-1]
                    ) + (
                            (grid[:, k + 1:] - x)
                            / (grid[:, k + 1:] - grid[:, 1:(-k)])
                            * bases[:, :, 1:]
                    )

        assert bases.size() == (
            x.size(0),
            self.in_features,
            self.grid_size + self.spline_order,
        )
        return bases.contiguous()

    def curve2coeff(self, x: torch.Tensor, y: torch.Tensor):
        """
        Compute the coefficients of the curve that interpolates the given points.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).
            y (torch.Tensor): Output tensor of shape (batch_size, in_features, out_features).

        Returns:
            torch.Tensor: Coefficients tensor of shape (out_features, in_features, grid_size + spline_order).
        """
        assert x.dim() == 2 and x.size(1) == self.in_features
        assert y.size() == (x.size(0), self.in_features, self.out_features)

        A = self.b_splines(x).transpose(
            0, 1
        )  # (in_features, batch_size, grid_size + spline_order)
        B = y.transpose(0, 1)  # (in_features, batch_size, out_features)
        solution = torch.linalg.lstsq(
            A, B
        ).solution  # (in_features, grid_size + spline_order, out_features)
        result = solution.permute(
            2, 0, 1
        )  # (out_features, in_features, grid_size + spline_order)

        assert result.size() == (
            self.out_features,
            self.in_features,
            self.grid_size + self.spline_order,
        )
        return result.contiguous()

    @property
    def scaled_spline_weight(self):
        return self.spline_weight * (
            self.spline_scaler.unsqueeze(-1)
            if self.enable_standalone_scale_spline
            else 1.0
        )

    def forward(self, x: torch.Tensor):
        assert x.size(-1) == self.in_features
        original_shape = x.shape
        x = x.view(-1, self.in_features)

        base_output = F.linear(self.base_activation(x), self.base_weight)
        spline_output = F.linear(
            self.b_splines(x).view(x.size(0), -1),
            self.scaled_spline_weight.view(self.out_features, -1),
        )
        output = base_output + spline_output

        output = output.view(*original_shape[:-1], self.out_features)
        return output

    @torch.no_grad()
    def update_grid(self, x: torch.Tensor, margin=0.01):
        assert x.dim() == 2 and x.size(1) == self.in_features
        batch = x.size(0)

        splines = self.b_splines(x)  # (batch, in, coeff)
        splines = splines.permute(1, 0, 2)  # (in, batch, coeff)
        orig_coeff = self.scaled_spline_weight  # (out, in, coeff)
        orig_coeff = orig_coeff.permute(1, 2, 0)  # (in, coeff, out)
        unreduced_spline_output = torch.bmm(splines, orig_coeff)  # (in, batch, out)
        unreduced_spline_output = unreduced_spline_output.permute(
            1, 0, 2
        )  # (batch, in, out)

        # sort each channel individually to collect data distribution
        x_sorted = torch.sort(x, dim=0)[0]
        grid_adaptive = x_sorted[
            torch.linspace(
                0, batch - 1, self.grid_size + 1, dtype=torch.int64, device=x.device
            )
        ]

        uniform_step = (x_sorted[-1] - x_sorted[0] + 2 * margin) / self.grid_size
        grid_uniform = (
                torch.arange(
                    self.grid_size + 1, dtype=torch.float32, device=x.device
                ).unsqueeze(1)
                * uniform_step
                + x_sorted[0]
                - margin
        )

        grid = self.grid_eps * grid_uniform + (1 - self.grid_eps) * grid_adaptive
        grid = torch.concatenate(
            [
                grid[:1]
                - uniform_step
                * torch.arange(self.spline_order, 0, -1, device=x.device).unsqueeze(1),
                grid,
                grid[-1:]
                + uniform_step
                * torch.arange(1, self.spline_order + 1, device=x.device).unsqueeze(1),
            ],
            dim=0,
        )

        self.grid.copy_(grid.T)
        self.spline_weight.data.copy_(self.curve2coeff(x, unreduced_spline_output))

    def regularization_loss(self, regularize_activation=1.0, regularize_entropy=1.0):
        """
        Compute the regularization loss.

        This is a dumb simulation of the original L1 regularization as stated in the
        paper, since the original one requires computing absolutes and entropy from the
        expanded (batch, in_features, out_features) intermediate tensor, which is hidden
        behind the F.linear function if we want an memory efficient implementation.

        The L1 regularization is now computed as mean absolute value of the spline
        weights. The authors implementation also includes this term in addition to the
        sample-based regularization.
        """
        l1_fake = self.spline_weight.abs().mean(-1)
        regularization_loss_activation = l1_fake.sum()
        p = l1_fake / regularization_loss_activation
        regularization_loss_entropy = -torch.sum(p * p.log())
        return (
                regularize_activation * regularization_loss_activation
                + regularize_entropy * regularization_loss_entropy
        )


class Gat_Kan_layer(nn.Module):
    def __init__(self, in_node_feats, out_node_feats, num_heads, grid_size, bias=True):
        super(Gat_Kan_layer, self).__init__()
        self._num_heads = num_heads
        self._out_node_feats = out_node_feats

        # Linear layers for node features
        self.fc_node = nn.Linear(2 * in_node_feats, out_node_feats * num_heads, bias=True)  # 修改输入维度
        self.fc_ni = nn.Linear(in_node_feats, out_node_feats * num_heads, bias=False)
        self.fc_nj = nn.Linear(in_node_feats, out_node_feats * num_heads, bias=False)

        # Attention mechanism
        self.attn = nn.Parameter(torch.FloatTensor(size=(1, num_heads, out_node_feats)))

        # KAN layers
        self.output_node = KANLinear(out_node_feats, out_node_feats,  5, 3, 0.1, 1.0, 1.0, base_activation=torch.nn.SiLU, grid_eps=0.02,
                      grid_range=[-1, 1])
        self.node_kan = KANLinear(in_node_feats * 2, in_node_feats * 2,  5, 3, 0.1, 1.0, 1.0, base_activation=torch.nn.SiLU, grid_eps=0.02,
                      grid_range=[-1, 1])

        # Bias and LayerNorm
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(size=(num_heads * out_node_feats,)))
        else:
            self.register_buffer('bias', None)
        self.layer_norm = nn.LayerNorm(out_node_feats * num_heads)  # 添加 LayerNorm
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.fc_node.weight)
        nn.init.xavier_uniform_(self.fc_ni.weight)
        nn.init.xavier_uniform_(self.fc_nj.weight)
        nn.init.xavier_uniform_(self.attn)
        if self.bias is not None:
            nn.init.constant_(self.bias, 0)

    def forward(self, x, edge_index, get_attention=False):
        row, col = edge_index

        # Transform node features
        f_ni = self.fc_ni(x)  # in_node_feats --> out_node_feats
        f_nj = self.fc_nj(x)  # in_node_feats --> out_node_feats

        # Compute attention scores
        f_out = f_ni[row] + f_nj[col]
        if self.bias is not None:
            f_out = f_out + self.bias
        f_out = F.leaky_relu(f_out, negative_slope=0.01)
        f_out = f_out.view(-1, self._num_heads, self._out_node_feats)

        # Stable softmax for attention
        e = (f_out * self.attn).sum(dim=-1).unsqueeze(-1)
        alpha = softmax(e, edge_index[1])  # 使用 torch_geometric.utils.softmax

        # Message passing
        m_feats = torch.cat((x[row], x[col]), dim=1)
        m_feats = self.node_kan(m_feats)  # New node embedding

        h_out = self.fc_node(m_feats).view(-1, self._num_heads, self._out_node_feats)
        h_out = h_out * alpha

        # Aggregate messages to nodes
        h_out = scatter_add(h_out, edge_index[1], dim=0, dim_size=x.size(0))  # 聚合到目标节点

        # Layer normalization and activation
        h_out = self.layer_norm(h_out.view(-1, self._num_heads * self._out_node_feats))
        h_out = F.leaky_relu(h_out, negative_slope=0.01)

        h_out = torch.sum(h_out.view(-1, self._num_heads, self._out_node_feats), dim=1)
        out_n = self.output_node(h_out)

        if get_attention:
            return out_n, alpha
        else:
            return out_n


class kanGATNet(nn.Module):
    def __init__(self, esm_embeds, n_heads, drop_prob, n_output):
        super(kanGATNet, self).__init__()
        self.esm_embeds = esm_embeds
        self.n_heads = n_heads
        self.drop_prob = drop_prob
        self.grid_size = 3

        # GAT-KAN layers
        self.gat_kan1 = Gat_Kan_layer(in_node_feats=esm_embeds, out_node_feats=esm_embeds,
                                      num_heads=n_heads, grid_size=self.grid_size)
        self.gat_kan2 = Gat_Kan_layer(in_node_feats=esm_embeds, out_node_feats=esm_embeds,
                                      num_heads=n_heads, grid_size=self.grid_size)

        # Readout layers
        self.fc_g1 = KANLinear(esm_embeds, 16)#, self.grid_size, addbias=True
        self.fc_g2 = KANLinear(16, n_output)#, self.grid_size, addbias=True
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(drop_prob)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        # GAT-KAN layers
        x = F.dropout(x, p=self.drop_prob, training=self.training)
        x = F.elu(self.gat_kan1(x, edge_index))
        x = F.dropout(x, p=self.drop_prob, training=self.training)
        x = self.gat_kan2(x, edge_index)
        x = self.relu(x)

        # Global max pooling
        x = gmp(x, batch)

        # Readout layers
        x = self.fc_g1(x)
        x = self.relu(x)
        x = self.dropout(x)
        out = self.fc_g2(x)

        return out

# class KAN_linear(torch.nn.Module):
#     def __init__(
#             self,
#             in_features,
#             out_features,
#             grid_size=5,
#             spline_order=3,
#             scale_noise=0.1,
#             scale_base=1.0,
#             scale_spline=1.0,
#             enable_standalone_scale_spline=True,
#             base_activation=torch.nn.SiLU,
#             grid_eps=0.02,
#             grid_range=[-1, 1],
#     ):
#         super(KAN_linear, self).__init__()
#         self.in_features = in_features
#         self.out_features = out_features
#         self.grid_size = grid_size
#         self.spline_order = spline_order
#
#         h = (grid_range[1] - grid_range[0]) / grid_size
#         grid = (
#             (
#                     torch.arange(-spline_order, grid_size + spline_order + 1) * h
#                     + grid_range[0]
#             )
#             .expand(in_features, -1)
#             .contiguous()
#         )
#         self.register_buffer("grid", grid)
#
#         self.base_weight = torch.nn.Parameter(torch.Tensor(out_features, in_features))
#         self.spline_weight = torch.nn.Parameter(
#             torch.Tensor(out_features, in_features, grid_size + spline_order)
#         )
#         if enable_standalone_scale_spline:
#             self.spline_scaler = torch.nn.Parameter(
#                 torch.Tensor(out_features, in_features)
#             )
#
#         self.scale_noise = scale_noise
#         self.scale_base = scale_base
#         self.scale_spline = scale_spline
#         self.enable_standalone_scale_spline = enable_standalone_scale_spline
#         self.base_activation = base_activation()
#         self.grid_eps = grid_eps
#
#         self.reset_parameters()
#
#     def reset_parameters(self):
#         torch.nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * self.scale_base)
#         with torch.no_grad():
#             noise = (
#                     (
#                             torch.rand(self.grid_size + 1, self.in_features, self.out_features)
#                             - 1 / 2
#                     )
#                     * self.scale_noise
#                     / self.grid_size
#             )
#             self.spline_weight.data.copy_(
#                 (self.scale_spline if not self.enable_standalone_scale_spline else 1.0)
#                 * self.curve2coeff(
#                     self.grid.T[self.spline_order: -self.spline_order],
#                     noise,
#                 )
#             )
#             if self.enable_standalone_scale_spline:
#                 # torch.nn.init.constant_(self.spline_scaler, self.scale_spline)
#                 torch.nn.init.kaiming_uniform_(self.spline_scaler, a=math.sqrt(5) * self.scale_spline)
#
#     def b_splines(self, x: torch.Tensor):
#         """
#         Compute the B-spline bases for the given input tensor.
#
#         Args:
#             x (torch.Tensor): Input tensor of shape (batch_size, in_features).
#
#         Returns:
#             torch.Tensor: B-spline bases tensor of shape (batch_size, in_features, grid_size + spline_order).
#         """
#         assert x.dim() == 2 and x.size(1) == self.in_features
#
#         grid: torch.Tensor = (
#             self.grid
#         )  # (in_features, grid_size + 2 * spline_order + 1)
#         x = x.unsqueeze(-1)
#         bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
#         for k in range(1, self.spline_order + 1):
#             bases = (
#                             (x - grid[:, : -(k + 1)])
#                             / (grid[:, k:-1] - grid[:, : -(k + 1)])
#                             * bases[:, :, :-1]
#                     ) + (
#                             (grid[:, k + 1:] - x)
#                             / (grid[:, k + 1:] - grid[:, 1:(-k)])
#                             * bases[:, :, 1:]
#                     )
#
#         assert bases.size() == (
#             x.size(0),
#             self.in_features,
#             self.grid_size + self.spline_order,
#         )
#         return bases.contiguous()
#
#     def curve2coeff(self, x: torch.Tensor, y: torch.Tensor):
#         """
#         Compute the coefficients of the curve that interpolates the given points.
#
#         Args:
#             x (torch.Tensor): Input tensor of shape (batch_size, in_features).
#             y (torch.Tensor): Output tensor of shape (batch_size, in_features, out_features).
#
#         Returns:
#             torch.Tensor: Coefficients tensor of shape (out_features, in_features, grid_size + spline_order).
#         """
#         assert x.dim() == 2 and x.size(1) == self.in_features
#         assert y.size() == (x.size(0), self.in_features, self.out_features)
#
#         A = self.b_splines(x).transpose(
#             0, 1
#         )  # (in_features, batch_size, grid_size + spline_order)
#         B = y.transpose(0, 1)  # (in_features, batch_size, out_features)
#         solution = torch.linalg.lstsq(
#             A, B
#         ).solution  # (in_features, grid_size + spline_order, out_features)
#         result = solution.permute(
#             2, 0, 1
#         )  # (out_features, in_features, grid_size + spline_order)
#
#         assert result.size() == (
#             self.out_features,
#             self.in_features,
#             self.grid_size + self.spline_order,
#         )
#         return result.contiguous()
#
#     @property
#     def scaled_spline_weight(self):
#         return self.spline_weight * (
#             self.spline_scaler.unsqueeze(-1)
#             if self.enable_standalone_scale_spline
#             else 1.0
#         )
#
#     def forward(self, x: torch.Tensor):
#         assert x.size(-1) == self.in_features
#         original_shape = x.shape
#         x = x.view(-1, self.in_features)
#
#         base_output = F.linear(self.base_activation(x), self.base_weight)
#         spline_output = F.linear(
#             self.b_splines(x).view(x.size(0), -1),
#             self.scaled_spline_weight.view(self.out_features, -1),
#         )
#         output = base_output + spline_output
#
#         output = output.view(*original_shape[:-1], self.out_features)
#         return output
#
#     @torch.no_grad()
#     def update_grid(self, x: torch.Tensor, margin=0.01):
#         assert x.dim() == 2 and x.size(1) == self.in_features
#         batch = x.size(0)
#
#         splines = self.b_splines(x)  # (batch, in, coeff)
#         splines = splines.permute(1, 0, 2)  # (in, batch, coeff)
#         orig_coeff = self.scaled_spline_weight  # (out, in, coeff)
#         orig_coeff = orig_coeff.permute(1, 2, 0)  # (in, coeff, out)
#         unreduced_spline_output = torch.bmm(splines, orig_coeff)  # (in, batch, out)
#         unreduced_spline_output = unreduced_spline_output.permute(
#             1, 0, 2
#         )  # (batch, in, out)
#
#         # sort each channel individually to collect data distribution
#         x_sorted = torch.sort(x, dim=0)[0]
#         grid_adaptive = x_sorted[
#             torch.linspace(
#                 0, batch - 1, self.grid_size + 1, dtype=torch.int64, device=x.device
#             )
#         ]
#
#         uniform_step = (x_sorted[-1] - x_sorted[0] + 2 * margin) / self.grid_size
#         grid_uniform = (
#                 torch.arange(
#                     self.grid_size + 1, dtype=torch.float32, device=x.device
#                 ).unsqueeze(1)
#                 * uniform_step
#                 + x_sorted[0]
#                 - margin
#         )
#
#         grid = self.grid_eps * grid_uniform + (1 - self.grid_eps) * grid_adaptive
#         grid = torch.concatenate(
#             [
#                 grid[:1]
#                 - uniform_step
#                 * torch.arange(self.spline_order, 0, -1, device=x.device).unsqueeze(1),
#                 grid,
#                 grid[-1:]
#                 + uniform_step
#                 * torch.arange(1, self.spline_order + 1, device=x.device).unsqueeze(1),
#             ],
#             dim=0,
#         )
#
#         self.grid.copy_(grid.T)
#         self.spline_weight.data.copy_(self.curve2coeff(x, unreduced_spline_output))
#
#     def regularization_loss(self, regularize_activation=1.0, regularize_entropy=1.0):
#         """
#         Compute the regularization loss.
#
#         This is a dumb simulation of the original L1 regularization as stated in the
#         paper, since the original one requires computing absolutes and entropy from the
#         expanded (batch, in_features, out_features) intermediate tensor, which is hidden
#         behind the F.linear function if we want an memory efficient implementation.
#
#         The L1 regularization is now computed as mean absolute value of the spline
#         weights. The authors implementation also includes this term in addition to the
#         sample-based regularization.
#         """
#         l1_fake = self.spline_weight.abs().mean(-1)
#         regularization_loss_activation = l1_fake.sum()
#         p = l1_fake / regularization_loss_activation
#         regularization_loss_entropy = -torch.sum(p * p.log())
#         return (
#                 regularize_activation * regularization_loss_activation
#                 + regularize_entropy * regularization_loss_entropy
#         )
# class Gat_Kan_layer(MessagePassing):
#     def __init__(self, in_node_feats, in_edge_feats, out_node_feats, out_edge_feats, num_heads, grid_size, bias=True):
#         super(Gat_Kan_layer, self).__init__(aggr='add')  # we use the sum aggregation function
#         self._num_heads = num_heads
#         self._out_node_feats = out_node_feats
#         self._out_edge_feats = out_edge_feats
#
#         self.fc_node = nn.Linear(in_node_feats + in_edge_feats, out_node_feats * num_heads, bias=True)
#         self.fc_ni = nn.Linear(in_node_feats, out_edge_feats * num_heads, bias=False)
#         self.fc_fij = nn.Linear(in_edge_feats, out_edge_feats * num_heads, bias=False)
#         self.fc_nj = nn.Linear(in_node_feats, out_edge_feats * num_heads, bias=False)
#
#         self.attn = nn.Parameter(torch.FloatTensor(size=(1, num_heads, out_edge_feats)))
#         self.output_node = KAN_linear(out_node_feats, out_node_feats, grid_size)#, addbias=True
#         self.output_edge = KAN_linear(out_edge_feats, out_edge_feats, grid_size)#, addbias=True
#         self.edge_kan = KAN_linear(out_edge_feats * num_heads, out_edge_feats * num_heads)#, gridsize=1, addbias=True
#         self.node_kan = KAN_linear(in_node_feats + in_edge_feats, in_node_feats + in_edge_feats)#, gridsize=1, addbias=True
#
#         if bias:
#             self.bias = nn.Parameter(torch.FloatTensor(size=(num_heads * out_edge_feats,)))
#         else:
#             self.register_buffer('bias', None)
#
#         self.reset_parameters()
#
#     def reset_parameters(self):
#         nn.init.xavier_normal_(self.fc_node.weight)
#         nn.init.xavier_normal_(self.fc_ni.weight)
#         nn.init.xavier_normal_(self.fc_fij.weight)
#         nn.init.xavier_normal_(self.fc_nj.weight)
#         nn.init.xavier_normal_(self.attn)
#         if self.bias is not None:
#             nn.init.constant_(self.bias, 0)
#
#     def forward(self, x, edge_index, edge_attr):
#         f_ni = self.fc_ni(x)  # in_node_feats --> out_edge_feats
#         f_nj = self.fc_nj(x)  # in_node_feats --> out_edge_feats
#         f_fij = self.fc_fij(edge_attr)  # in_edge_feats --> out_edge_feats
#
#         # Message passing with the edges
#         out = self.propagate(edge_index, x=x, edge_attr=edge_attr, f_ni=f_ni, f_nj=f_nj, f_fij=f_fij)
#
#         return out
#
#     def message(self, x_j, f_ni, f_nj, f_fij):
#         # Compute the message based on node features, edge features, and learned parameters
#         return f_ni + f_nj + f_fij
#
#     def update(self, aggr_out):
#         # Combine the aggregated message and node features, followed by a non-linearity
#         return F.leaky_relu(aggr_out)
#
#
# class kanGATNet(nn.Module):
#     def __init__(self, esm_embeds, n_heads, drop_prob, n_output):
#         super(kanGATNet, self).__init__()
#         self.esm_embeds = esm_embeds
#         self.n_heads = n_heads
#         self.drop_prob = drop_prob
#         self.n_output = n_output
#
#         self.node_kan_line = KAN_linear(esm_embeds, n_output, grid_size=7)  # Set grid_size as 5 as example
#         self.edge_kan_line = KAN_linear(esm_embeds, n_output, grid_size=7)
#
#         self.leaky_relu = nn.LeakyReLU()
#
#         # First attention layer
#         self.attention_1 = Gat_Kan_layer(in_node_feats=esm_embeds,
#                                          in_edge_feats=esm_embeds,
#                                          out_node_feats=esm_embeds,#n_output
#                                          out_edge_feats=esm_embeds,#n_output
#                                          num_heads=self.n_heads,
#                                          grid_size=7)
#
#         # Second attention layer
#         self.attention_2 = Gat_Kan_layer(in_node_feats=esm_embeds*n_heads,#n_output
#                                          in_edge_feats=esm_embeds*n_heads,#n_output
#                                          out_node_feats=esm_embeds,#n_output
#                                          out_edge_feats=esm_embeds,#n_output
#                                          num_heads=self.n_heads,
#                                          grid_size=7)
#
#         # Third attention layer
#         # self.attention_3 = Gat_Kan_layer(in_node_feats=esm_embeds*n_heads*n_heads,#n_output
#         #                                  in_edge_feats=esm_embeds*n_heads*n_heads,#n_output
#         #                                  out_node_feats=esm_embeds*n_heads,#n_output
#         #                                  out_edge_feats=esm_embeds*n_heads,#n_output
#         #                                  num_heads=self.n_heads,
#         #                                  grid_size=5)
#
#         self.ln1 = nn.LayerNorm(esm_embeds)#esm_embeds*n_heads
#         self.ln2 = nn.LayerNorm(256)
#         #self.ln3 = nn.LayerNorm(256)
#
#         # Output layers
#         self.Readout_1 = KAN_linear(256, 64, grid_size=7)#, addbias=False
#         self.Readout_2 = KAN_linear(64, n_output, grid_size=7)#, addbias=True
#         self.sigmoid = nn.Sigmoid()
#
#         # Dropout layers
#         self.dropout = nn.Dropout(p=drop_prob)
#
#     def forward(self, data):
#         x, edge_index, batch = data.x, data.edge_index, data.batch
#         edge_attr = data.edge_attr
#
#         # Apply the first attention layer
#         x = F.relu(self.ln1(self.attention_1(x, edge_index, edge_attr)))
#         x = self.dropout(x)  # Apply dropout after the first attention layer
#
#         # Apply the second attention layer
#
#         # x = F.relu(self.ln2(self.attention_2(x, edge_index, edge_attr)))
#         x = self.ln2(self.attention_2(x, edge_index, edge_attr))
#         x = self.dropout(x)  # Apply dropout after the second attention layer
#
#         # Apply the third attention layer
#         # x = self.ln3(self.attention_3(x, edge_index, edge_attr))
#         # x = self.dropout(x)  # Apply dropout after the third attention layer
#
#         # Apply LeakyReLU activation
#         x = self.leaky_relu(x)
#
#         # Pooling
#         y = global_mean_pool(x, batch)
#
#         # Apply the first Readout layer
#         y = self.Readout_1(y)
#         y = self.dropout(y)  # Apply dropout after the first Readout layer
#
#         # Apply LeakyReLU activation
#         y = self.leaky_relu(y)
#
#         # Apply the second Readout layer
#         out = self.Readout_2(y)
#
#         # Apply sigmoid activation
#         #out = self.sigmoid(out)
#
#         return out

#源代碼append格式
# class kanGATNet(nn.Module):
#     def __init__(self, esm_embeds, n_heads, drop_prob, n_output):
#         super(kanGATNet, self).__init__()
#         self.esm_embeds = esm_embeds
#         self.n_heads = n_heads
#         self.drop_prob = drop_prob
#         self.n_output = n_output
#
#         self.node_kan_line = KAN_linear(esm_embeds, n_output, grid_size=5)  # Set grid_size as 5 as example#addbias=False
#         self.edge_kan_line = KAN_linear(esm_embeds, n_output, grid_size=5)#, addbias=False
#
#         self.attentions = nn.ModuleList()
#
#         # Create the first attention layer
#         self.attentions.append(Gat_Kan_layer(in_node_feats=esm_embeds,
#                                              in_edge_feats=esm_embeds,
#                                              out_node_feats=n_output,
#                                              out_edge_feats=n_output,
#                                              num_heads=self.n_heads,
#                                              grid_size=5))
#
#         # Create subsequent attention layers
#         for _ in range(2):  # Use 3 layers in total as example
#             self.attentions.append(Gat_Kan_layer(in_node_feats=n_output,
#                                                  in_edge_feats=n_output,
#                                                  out_node_feats=n_output,
#                                                  out_edge_feats=n_output,
#                                                  num_heads=self.n_heads,
#                                                  grid_size=5))
#
#         self.leaky_relu = nn.LeakyReLU()
#
#         # Output layers
#         self.Readout = nn.Sequential(
#             KAN_linear(n_output, n_output, grid_size=5),#, addbias=False
#             self.leaky_relu,
#             KAN_linear(n_output, n_output, grid_size=5),#, addbias=True
#             nn.Sigmoid()
#         )
#
#     def forward(self, data):
#         x, edge_index, batch = data.x, data.edge_index, data.batch
#
#         for atten in self.attentions:
#             x = atten(x, edge_index, edge_attr=data.edge_attr)
#
#         out1 = F.leaky_relu(x)
#
#         # Pooling
#         y = global_mean_pool(out1, batch)
#
#         out = self.Readout(y)
#
#         return out
