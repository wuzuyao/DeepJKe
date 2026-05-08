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

class JacobiKANLinear(torch.nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        degree=5,
        a=1.0,
        b=1.0,
        scale_base=1.0,
        scale_jacobi=1.0,
        base_activation=torch.nn.SiLU,
        use_bias=True,
    ):
        """
        初始化 JacobiKANLinear 层。

        参数:
            in_features (int): 输入特征的维度。
            out_features (int): 输出特征的维度。
            degree (int): Jacobi 多项式的最高阶数。
                该参数控制 Jacobi 多项式的阶数，决定了多项式的复杂度。
                更高的 degree 值意味着使用更高阶的多项式，可以捕捉到输入信号中的更多复杂模式。
            a (float): Jacobi 多项式的参数 a。
                控制多项式的形状，不同的参数组合可以得到不同形状的多项式。
            b (float): Jacobi 多项式的参数 b。
                同样控制多项式的形状。
            scale_base (float): 基础权重初始化的缩放因子。
                该参数用于在初始化基础权重（即 base_weight）时对初始化值进行缩放。
            scale_jacobi (float): Jacobi 系数初始化的缩放因子。
                该参数控制初始化 Jacobi 系数（jacobi_coeffs）时的值范围。
            base_activation (nn.Module): 基础激活函数类。
            use_bias (bool): 是否使用偏置项。
        """
        super(JacobiKANLinear, self).__init__()
        self.in_features = in_features  # 输入特征数
        self.out_features = out_features  # 输出特征数
        self.degree = degree  # Jacobi 多项式的最高阶数
        self.a = a  # Jacobi 多项式的参数 a
        self.b = b  # Jacobi 多项式的参数 b
        self.scale_base = scale_base  # 基础权重缩放因子
        self.scale_jacobi = scale_jacobi  # Jacobi 系数缩放因子
        self.base_activation = base_activation()  # 基础激活函数实例
        self.use_bias = use_bias  # 是否使用偏置项

        # 初始化基础权重参数，形状为 (out_features, in_features)
        self.base_weight = torch.nn.Parameter(torch.Tensor(out_features, in_features))

        # 初始化 Jacobi 系数参数，形状为 (out_features, in_features, degree + 1)
        self.jacobi_coeffs = torch.nn.Parameter(
            torch.Tensor(out_features, in_features, degree + 1)
        )

        if self.use_bias:
            # 初始化偏置项，形状为 (out_features,)
            self.bias = torch.nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        # 使用 Kaiming 初始化基础权重参数 base_weight
        torch.nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * self.scale_base)

        # 初始化 Jacobi 系数参数 jacobi_coeffs
        with torch.no_grad():
            std = self.scale_jacobi / (self.in_features * math.sqrt(self.degree + 1))
            self.jacobi_coeffs.normal_(mean=0.0, std=std)

        if self.use_bias:
            fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(self.base_weight)
            bound = 1 / math.sqrt(fan_in)
            torch.nn.init.uniform_(self.bias, -bound, bound)

    def jacobi_polynomials(self, x: torch.Tensor):
        """
        计算输入 x 的 Jacobi 多项式值。

        参数:
            x (torch.Tensor): 输入张量，形状为 (batch_size, in_features)

        返回:
            torch.Tensor: Jacobi 多项式值，形状为 (batch_size, in_features, degree + 1)
        """
        # 将 x 缩放到 [-1, 1] 区间
        x = torch.tanh(x)

        batch_size, in_features = x.size()
        # 初始化 Jacobi 多项式张量，存储所有阶的值
        jacobi = torch.zeros(batch_size, in_features, self.degree + 1, device=x.device)
        jacobi[:, :, 0] = 1.0  # P_0(x) = 1

        if self.degree >= 1:
            jacobi[:, :, 1] = 0.5 * ((2 * (self.a + 1)) * x + (self.a - self.b))  # P_1(x)

        # 递推计算 Jacobi 多项式
        for n in range(2, self.degree + 1):
            n_minus_1 = jacobi[:, :, n - 1]  # P_{n-1}(x)
            n_minus_2 = jacobi[:, :, n - 2]  # P_{n-2}(x)

            k = n - 1
            alpha_n = 2 * k * (k + self.a + self.b) * (2 * k + self.a + self.b - 2)
            beta_n = (2 * k + self.a + self.b - 1) * (self.a ** 2 - self.b ** 2)
            gamma_n = (2 * k + self.a + self.b - 2) * (2 * k + self.a + self.b - 1) * (2 * k + self.a + self.b)
            delta_n = 2 * (k + self.a - 1) * (k + self.b - 1) * (2 * k + self.a + self.b)

            A = (beta_n + alpha_n * x) / gamma_n
            B = delta_n / gamma_n

            # 使用新张量保存当前递推结果
            next_jacobi = A * n_minus_1 - B * n_minus_2
            jacobi = torch.cat([jacobi[:, :, :n], next_jacobi.unsqueeze(2)], dim=2)

        return jacobi  # 形状为 (batch_size, in_features, degree + 1)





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

        # 计算 Jacobi 多项式的值
        P_n = self.jacobi_polynomials(x)  # 形状为 (batch_size, in_features, degree + 1)

        # 计算 Jacobi 部分的输出
        # 将 jacobi_coeffs 转换为形状 (out_features, in_features, degree + 1)
        # 使用 einsum 进行高效的张量乘法
        jacobi_output = torch.einsum('bik,oik->bo', P_n, self.jacobi_coeffs)

        # 合并基础输出和 Jacobi 输出
        output = base_output + jacobi_output

        # 加上偏置项
        if self.use_bias:
            output += self.bias

        # 恢复输出张量的形状
        output = output.view(*original_shape[:-1], self.out_features)

        return output

    def regularization_loss(self, regularize_coeffs=1.0):
        """
        计算 Jacobi 系数的正则化损失。

        参数:
            regularize_coeffs (float): 正则化系数。

        返回:
            torch.Tensor: 正则化损失值。
        """
        # 计算 Jacobi 系数的 L2 范数
        coeffs_l2 = self.jacobi_coeffs.pow(2).mean()
        return regularize_coeffs * coeffs_l2


class kanJacobiConv(MessagePassing):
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
            JacobiKANLinear(
                in_channels,
                out_channels,
                degree=5,
                a=1.0,
                b=1.0,
                scale_base=1.0,
                scale_jacobi=1.0,
                base_activation=torch.nn.SiLU,
                use_bias=True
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


class JacobikanGCNNet(torch.nn.Module):
    def __init__(self, esm_embeds, drop_prob, n_output):
        super(JacobikanGCNNet, self).__init__()
        # 初始化卷积层
        self.conv1 = kanJacobiConv(esm_embeds, 512, K=1)
        self.conv2 = kanJacobiConv(512, 256, K=2)
        self.conv3 = kanJacobiConv(256, 128, K=4)

        # LayerNorm 层
        self.ln1 = nn.LayerNorm(512)
        self.ln2 = nn.LayerNorm(256)
        self.ln3 = nn.LayerNorm(128)

        # 全连接层
        self.fc = JacobiKANLinear(128, n_output)  # n_output 是最终的类别数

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

        x = gmp(x, batch)  # 聚合得到图级特征 embedding

        out = self.fc(x)

        # 修改这里：同时返回预测 logits 和图级特征 x
        return out, x
#         # 图级池化（Global Max Pooling）
#         x = gmp(x, batch)  # 根据 batch 信息进行池化，聚合图级特征
#
#         # 通过全连接层进行分类
#         out = self.fc(x)
#         #x = self.fc(x)
#
#         # 输出类别的对数概率
#         return out
# # class JacobiKAN(torch.nn.Module):
#     def __init__(
#         self,
#         layers_hidden,
#         degree=5,
#         a=1.0,
#         b=1.0,
#         scale_base=1.0,
#         scale_jacobi=1.0,
#         base_activation=torch.nn.SiLU,
#         use_bias=True,
#     ):
#         """
#         初始化 JacobiKAN 模型。
#
#         参数:
#             layers_hidden (list): 每层的输入和输出特征数列表。
#             degree (int): Jacobi 多项式的最高阶数。
#             a (float): Jacobi 多项式的参数 a。
#             b (float): Jacobi 多项式的参数 b。
#             scale_base (float): 基础权重初始化时的缩放系数。
#             scale_jacobi (float): Jacobi 系数初始化时的缩放系数。
#             base_activation (nn.Module): 基础激活函数类。
#             use_bias (bool): 是否使用偏置项。
#         """
#         super(JacobiKAN, self).__init__()
#
#         # 初始化模型层
#         self.layers = torch.nn.ModuleList()
#         for in_features, out_features in zip(layers_hidden, layers_hidden[1:]):
#             self.layers.append(
#                 JacobiKANLinear(
#                     in_features,
#                     out_features,
#                     degree=degree,
#                     a=a,
#                     b=b,
#                     scale_base=scale_base,
#                     scale_jacobi=scale_jacobi,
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
# def demo():
#
#     # 定义模型的隐藏层结构，每层的输入和输出维度
#     layers_hidden = [64, 128, 256, 128, 64, 32]
#
#     # 创建 JacobiKAN 模型
#     model = JacobiKAN(
#         layers_hidden=layers_hidden,
#         degree=5,  # 设置 Jacobi 多项式的最高阶数
#         a=1.0,     # Jacobi 多项式的参数 a
#         b=1.0,     # Jacobi 多项式的参数 b
#         scale_base=1.0,
#         scale_jacobi=1.0,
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
# JacobiKAN                                [32]                      --
# ├─ModuleList: 1-1                        --                        --
# │    └─JacobiKANLinear: 2-1              [128]                     57,472
# │    │    └─ReLU: 3-1                    [1, 64]                   --
# │    └─JacobiKANLinear: 2-2              [256]                     229,632
# │    │    └─ReLU: 3-2                    [1, 128]                  --
# │    └─JacobiKANLinear: 2-3              [128]                     229,504
# │    │    └─ReLU: 3-3                    [1, 256]                  --
# │    └─JacobiKANLinear: 2-4              [64]                      57,408
# │    │    └─ReLU: 3-4                    [1, 128]                  --
# │    └─JacobiKANLinear: 2-5              [32]                      14,368
# │    │    └─ReLU: 3-5                    [1, 64]                   --
# ==========================================================================================
# Total params: 588,384