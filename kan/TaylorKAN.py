import torch
import torch.nn.functional as F
import math
from torch_geometric.nn import global_max_pool as gmp  # 图级池化
from typing import Optional
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.nn import GATConv,  BatchNorm # noqa
import torch.nn as nn
from torch_geometric.nn import GINConv,  BatchNorm
from torch.nn import Sequential as Seq, Linear as Lin, ReLU
from torch_geometric.nn import GCNConv, SAGEConv,GraphConv,ChebConv
from torch_geometric.utils import *
from torch_geometric.nn.conv import MessagePassing
from typing import Optional
from torch import Tensor
from torch.nn import Parameter
import math

from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.nn.inits import zeros
from torch_geometric.typing import OptTensor
from torch_geometric.utils import get_laplacian

class TaylorKANLinear(torch.nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        order=3,
        scale_base=1.0,
        scale_taylor=1.0,
        base_activation=torch.nn.SiLU,
        use_bias=True,
    ):
        """
        初始化 TaylorKANLinear 层。

        参数:
            in_features (int): 输入特征的维度。
            out_features (int): 输出特征的维度。
            order (int): 泰勒级数的阶数。
                该参数控制泰勒级数展开的最高阶数，决定了非线性表达的复杂度。
            scale_base (float): 基础权重初始化的缩放因子。
                该参数用于在初始化基础权重（即 base_weight）时对初始化值进行缩放。
            scale_taylor (float): 泰勒系数初始化的缩放因子。
                该参数控制初始化泰勒系数（taylor_coeffs）时的值范围。
            base_activation (nn.Module): 基础激活函数类。
            use_bias (bool): 是否使用偏置项。
        """
        super(TaylorKANLinear, self).__init__()
        self.in_features = in_features  # 输入特征数
        self.out_features = out_features  # 输出特征数
        self.order = order  # 泰勒级数的阶数
        self.scale_base = scale_base  # 基础权重缩放因子
        self.scale_taylor = scale_taylor  # 泰勒系数缩放因子
        self.base_activation = base_activation()  # 基础激活函数实例
        self.use_bias = use_bias  # 是否使用偏置项

        # 初始化基础权重参数，形状为 (out_features, in_features)
        self.base_weight = torch.nn.Parameter(torch.Tensor(out_features, in_features))

        # 初始化泰勒系数参数，形状为 (out_features, in_features, order)
        self.taylor_coeffs = torch.nn.Parameter(
            torch.Tensor(out_features, in_features, order)
        )

        if self.use_bias:
            # 初始化偏置项，形状为 (out_features,)
            self.bias = torch.nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        # 使用 Kaiming 初始化基础权重参数 base_weight
        torch.nn.init.kaiming_uniform_(
            self.base_weight, a=math.sqrt(5) * self.scale_base
        )

        # 初始化泰勒系数参数 taylor_coeffs
        with torch.no_grad():
            std = self.scale_taylor / (self.in_features * math.sqrt(self.order))
            self.taylor_coeffs.normal_(mean=0.0, std=std)

        if self.use_bias:
            fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(self.base_weight)
            bound = 1 / math.sqrt(fan_in)
            torch.nn.init.uniform_(self.bias, -bound, bound)

    def taylor_series(self, x: torch.Tensor):
        """
        计算输入 x 的泰勒级数展开。

        参数:
            x (torch.Tensor): 输入张量，形状为 (batch_size, in_features)

        返回:
            torch.Tensor: 泰勒级数的输出，形状为 (batch_size, out_features)
        """
        batch_size = x.size(0)

        # 扩展 x，为了与 taylor_coeffs 相乘
        x_expanded = x.unsqueeze(1).unsqueeze(-1)  # (batch_size, 1, in_features, 1)

        # 计算每个阶数的 x 的幂次
        powers = torch.arange(self.order, device=x.device).view(1, 1, 1, -1)  # (1, 1, 1, order)
        x_powers = x_expanded ** powers  # (batch_size, 1, in_features, order)

        # 扩展 taylor_coeffs，以便与 x_powers 相乘
        taylor_coeffs_expanded = self.taylor_coeffs.unsqueeze(0)  # (1, out_features, in_features, order)

        # 计算泰勒级数展开的各项
        taylor_terms = x_powers * taylor_coeffs_expanded  # (batch_size, out_features, in_features, order)

        # 对输入特征维度和阶数维度求和
        taylor_output = taylor_terms.sum(dim=3).sum(dim=2)  # (batch_size, out_features)

        return taylor_output

    def forward(self, x: torch.Tensor):
        """
        实现模型的前向传播。

        参数:
            x (torch.Tensor): 输入张量，形状为 (..., in_features)。

        返回:
            torch.Tensor: 输出张量，形状为 (..., out_features)。
        """
        # 保存输入张量的原始形状
        original_shape = x.shape

        # 将输入展平成二维张量，形状为 (-1, in_features)
        x = x.view(-1, self.in_features)

        # 计算基础线性变换的输出
        base_output = F.linear(self.base_activation(x), self.base_weight)

        # 计算泰勒级数的输出
        taylor_output = self.taylor_series(x)  # (batch_size, out_features)

        # 合并基础输出和泰勒输出
        output = base_output + taylor_output

        # 加上偏置项
        if self.use_bias:
            output += self.bias

        # 恢复输出张量的形状
        output = output.view(*original_shape[:-1], self.out_features)

        return output

    def regularization_loss(self, regularize_coeffs=1.0):
        """
        计算泰勒系数的正则化损失。

        参数:
            regularize_coeffs (float): 正则化系数。

        返回:
            torch.Tensor: 正则化损失值。
        """
        # 计算泰勒系数的 L2 范数
        coeffs_l2 = self.taylor_coeffs.pow(2).mean()
        return regularize_coeffs * coeffs_l2

class kanTaylorConv(MessagePassing):
    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            K: int,
            normalization: Optional[str] = 'sym',
            bias: bool = True,
            **kwargs,
    ):
        kwargs.setdefault('aggr', 'add')
        super().__init__(**kwargs)

        assert K > 0
        assert normalization in [None, 'sym', 'rw'], 'Invalid normalization'

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.normalization = normalization
        self.lins = torch.nn.ModuleList([
            TaylorKANLinear(in_channels, out_channels, 3, 1.0, 1.0, base_activation=torch.nn.SiLU, use_bias=True ,
                      ) for _ in range(K)
        ])

        if bias:
            self.bias = Parameter(Tensor(out_channels))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()

    def reset_parameters(self):
        # Initialize all KANLinear layers in lins
        for lin in self.lins:
            lin.reset_parameters()  # Ensure KANLinear layers have their own reset_parameters method

        # Initialize bias if it exists
        if self.bias is not None:
            self.bias.data.fill_(0)

    def __norm__(
            self,
            edge_index: Tensor,
            num_nodes: Optional[int],
            edge_weight: OptTensor,
            normalization: Optional[str],
            lambda_max: OptTensor = None,
            dtype: Optional[int] = None,
            batch: OptTensor = None,
    ):
        edge_index, edge_weight = get_laplacian(edge_index, edge_weight, normalization, dtype,
                                                num_nodes)
        assert edge_weight is not None

        if lambda_max is None:
            lambda_max = 2.0 * edge_weight.max()
        elif not isinstance(lambda_max, Tensor):
            lambda_max = torch.tensor(lambda_max, dtype=dtype,
                                      device=edge_index.device)
        assert lambda_max is not None

        if batch is not None and lambda_max.numel() > 1:
            lambda_max = lambda_max[batch[edge_index[0]]]

        edge_weight = (2.0 * edge_weight) / lambda_max
        edge_weight.masked_fill_(edge_weight == float('inf'), 0)

        loop_mask = edge_index[0] == edge_index[1]
        edge_weight[loop_mask] -= 1

        return edge_index, edge_weight

    def forward(
            self,
            x: Tensor,
            edge_index: Tensor,
            edge_weight: OptTensor = None,
            batch: OptTensor = None,
            lambda_max: OptTensor = None,
    ) -> Tensor:

        edge_index, norm = self.__norm__(
            edge_index,
            x.size(self.node_dim),
            edge_weight,
            self.normalization,
            lambda_max,
            dtype=x.dtype,
            batch=batch,
        )

        Tx_0 = x
        Tx_1 = x  # Dummy.
        out = self.lins[0](Tx_0)

        # propagate_type: (x: Tensor, norm: Tensor)
        if len(self.lins) > 1:
            Tx_1 = self.propagate(edge_index, x=x, norm=norm)
            out = out + self.lins[1](Tx_1)

        for lin in self.lins[2:]:
            Tx_2 = self.propagate(edge_index, x=Tx_1, norm=norm)
            Tx_2 = 2. * Tx_2 - Tx_0
            out = out + lin.forward(Tx_2)
            Tx_0, Tx_1 = Tx_1, Tx_2

        if self.bias is not None:
            out = out + self.bias
        return out

    def message(self, x_j: Tensor, norm: Tensor) -> Tensor:
        return norm.view(-1, 1) * x_j

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}({self.in_channels}, '
                f'{self.out_channels}, K={len(self.lins)}, '
                f'normalization={self.normalization})')


class TaylorkanGCNNet(torch.nn.Module):
    def __init__(self, esm_embeds, drop_prob, n_output):
        super(TaylorkanGCNNet, self).__init__()
        # 初始化卷积层
        self.conv1 = kanTaylorConv(esm_embeds, 512, K=1)
        self.conv2 = kanTaylorConv(512, 256, K=2)
        self.conv3 = kanTaylorConv(256, 128, K=4)

        # LayerNorm 层
        self.ln1 = nn.LayerNorm(512)
        self.ln2 = nn.LayerNorm(256)
        self.ln3 = nn.LayerNorm(128)

        # 全连接层
        self.fc = TaylorKANLinear(128, n_output)  # n_output 是最终的类别数

        # Dropout层
        self.drop_prob = drop_prob
        self.dropout = nn.Dropout(drop_prob)

    def forward(self, data):
        # 获取图的输入数据
        x, edge_index, batch = data.x, data.edge_index, data.batch

        # 第一层卷积 + 激活 + LayerNorm + Dropout
        x = F.relu(self.ln1(self.conv1(x, edge_index)))#, edge_weight
        x = self.dropout(x)

        # 第二层卷积 + 激活 + LayerNorm + Dropout
        x = F.relu(self.ln2(self.conv2(x, edge_index)))#, edge_weight
        x = self.dropout(x)

        # 第三层卷积 + LayerNorm
        x = self.ln3(self.conv3(x, edge_index))#, edge_weight

        # 图级池化（Global Max Pooling）
        x = gmp(x, batch)  # 根据 batch 信息进行池化，聚合图级特征

        # 通过全连接层进行分类
        out = self.fc(x)
        #x = self.fc(x)

        # 输出类别的对数概率
        return out

# class TaylorKAN(torch.nn.Module):
#     def __init__(
#         self,
#         layers_hidden,
#         order=3,
#         scale_base=1.0,
#         scale_taylor=1.0,
#         base_activation=torch.nn.SiLU,
#         use_bias=True,
#     ):
#         """
#         初始化 TaylorKAN 模型。
#
#         参数:
#             layers_hidden (list): 每层的输入和输出特征数列表。
#             order (int): 泰勒级数的阶数。
#             scale_base (float): 基础权重初始化时的缩放系数。
#             scale_taylor (float): 泰勒系数初始化时的缩放系数。
#             base_activation (nn.Module): 基础激活函数类。
#             use_bias (bool): 是否使用偏置项。
#         """
#         super(TaylorKAN, self).__init__()
#
#         # 初始化模型层
#         self.layers = torch.nn.ModuleList()
#         for in_features, out_features in zip(layers_hidden, layers_hidden[1:]):
#             self.layers.append(
#                 TaylorKANLinear(
#                     in_features,
#                     out_features,
#                     order=order,
#                     scale_base=scale_base,
#                     scale_taylor=scale_taylor,
#                     base_activation=base_activation,
#                     use_bias=use_bias,
#                 )
#             )
#
#     def forward(self, x: torch.Tensor):
#         """
#         实现模型的前向传播。
#
#         参数:
#             x (torch.Tensor): 输入张量，形状为 (..., in_features)。
#
#         返回:
#             torch.Tensor: 输出张量，形状为 (..., out_features)。
#         """
#         for layer in self.layers:
#             x = layer(x)
#         return x
#
#     def regularization_loss(self, regularize_coeffs=1.0):
#         """
#         计算模型的正则化损失。
#
#         参数:
#             regularize_coeffs (float): 正则化系数。
#
#         返回:
#             float: 总的正则化损失。
#         """
#         return sum(
#             layer.regularization_loss(regularize_coeffs)
#             for layer in self.layers
#         )
#
#
# def demo():
#
#     # 定义模型的隐藏层结构，每层的输入和输出维度
#     layers_hidden = [64, 128, 256, 128, 64, 32]
#
#     # 创建 TaylorKAN 模型
#     model = TaylorKAN(
#         layers_hidden=layers_hidden,
#         order=5,  # 设置泰勒级数的阶数
#         scale_base=1.0,
#         scale_taylor=1.0,
#         base_activation=torch.nn.SiLU,  # 使用 SiLU 作为激活函数
#         use_bias=True,
#     )
#
#     # 打印模型结构
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     model.to(device)
#
#     # 使用torchsummary输出模型结构
#     summary(model, input_size=(64,))  # 假设输入特征为64维
#
# if __name__ == "__main__":
#     demo()

# ==========================================================================================
# Layer (type:depth-idx)                   Output Shape              Param #
# ==========================================================================================
# TaylorKAN                                [32]                      --
# ├─ModuleList: 1-1                        --                        --
# │    └─TaylorKANLinear: 2-1              [128]                     49,280
# │    │    └─SiLU: 3-1                    [1, 64]                   --
# │    └─TaylorKANLinear: 2-2              [256]                     196,864
# │    │    └─SiLU: 3-2                    [1, 128]                  --
# │    └─TaylorKANLinear: 2-3              [128]                     196,736
# │    │    └─SiLU: 3-3                    [1, 256]                  --
# │    └─TaylorKANLinear: 2-4              [64]                      49,216
# │    │    └─SiLU: 3-4                    [1, 128]                  --
# │    └─TaylorKANLinear: 2-5              [32]                      12,320
# │    │    └─SiLU: 3-5                    [1, 64]                   --
# ==========================================================================================
# Total params: 504,416