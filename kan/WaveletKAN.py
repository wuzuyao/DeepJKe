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

class WaveletKANLinear(torch.nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        wavelet_type='morlet',
        scale_base=1.0,
        scale_wavelet=1.0,
        base_activation=torch.nn.SiLU,
        use_bias=True,
    ):
        """
        初始化 WaveletKANLinear 层。

        参数:
            in_features (int): 输入特征的维度。
            out_features (int): 输出特征的维度。
            wavelet_type (str): 小波类型，可选值有 'mexican_hat', 'morlet', 'dog', 'meyer', 'shannon'。
                该参数指定使用的小波类型，不同的小波具有不同的特性。
            scale_base (float): 基础权重初始化的缩放因子。
                该参数用于在初始化基础权重（即 base_weight）时对初始化值进行缩放。
            scale_wavelet (float): 小波系数初始化的缩放因子。
                该参数控制初始化小波系数（wavelet_weights）时的值范围。
            base_activation (nn.Module): 基础激活函数类。
            use_bias (bool): 是否使用偏置项。
        """
        super(WaveletKANLinear, self).__init__()
        self.in_features = in_features  # 输入特征数
        self.out_features = out_features  # 输出特征数
        self.wavelet_type = wavelet_type  # 小波类型
        self.scale_base = scale_base  # 基础权重缩放因子
        self.scale_wavelet = scale_wavelet  # 小波系数缩放因子
        self.base_activation = base_activation()  # 基础激活函数实例
        self.use_bias = use_bias  # 是否使用偏置项

        # 初始化基础权重参数，形状为 (out_features, in_features)
        self.base_weight = torch.nn.Parameter(torch.Tensor(out_features, in_features))

        # 初始化小波系数参数，形状为 (out_features, in_features)
        self.wavelet_weights = torch.nn.Parameter(
            torch.Tensor(out_features, in_features)
        )

        # 初始化小波的尺度和位移参数
        self.scale = torch.nn.Parameter(torch.ones(out_features, in_features))
        self.translation = torch.nn.Parameter(torch.zeros(out_features, in_features))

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

        # 初始化小波系数参数 wavelet_weights
        with torch.no_grad():
            std = self.scale_wavelet / math.sqrt(self.in_features)
            self.wavelet_weights.uniform_(-std, std)

        # 初始化尺度和位移参数
        torch.nn.init.ones_(self.scale)
        torch.nn.init.zeros_(self.translation)

        if self.use_bias:
            fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(self.base_weight)
            bound = 1 / math.sqrt(fan_in)
            torch.nn.init.uniform_(self.bias, -bound, bound)

    def wavelet_transform(self, x):
        """
        计算输入 x 的小波变换。

        参数:
            x (torch.Tensor): 输入张量，形状为 (batch_size, in_features)

        返回:
            torch.Tensor: 小波变换的输出，形状为 (batch_size, out_features)
        """
        batch_size = x.size(0)

        # 扩展 x 为形状 (batch_size, 1, in_features)
        x_expanded = x.unsqueeze(1)


        # 获取尺度和位移参数，形状为 (out_features, in_features)
        scale = self.scale  # (out_features, in_features)
        translation = self.translation  # (out_features, in_features)

        # 扩展尺度和位移参数，形状为 (1, out_features, in_features)
        scale_expanded = scale.unsqueeze(0)
        translation_expanded = translation.unsqueeze(0)

        # 计算缩放后的输入
        x_scaled = (x_expanded - translation_expanded) / scale_expanded  # (batch_size, out_features, in_features)

        # 选择小波类型并计算小波函数值
        if self.wavelet_type == 'mexican_hat':
            term1 = (x_scaled ** 2 - 1)
            term2 = torch.exp(-0.5 * x_scaled ** 2)
            wavelet = term1 * term2
        elif self.wavelet_type == 'morlet':
            omega0 = 5.0  # 中心频率
            real = torch.cos(omega0 * x_scaled)
            envelope = torch.exp(-0.5 * x_scaled ** 2)
            wavelet = envelope * real
        elif self.wavelet_type == 'dog':
            # 高斯导数小波（Derivative of Gaussian）
            wavelet = -x_scaled * torch.exp(-0.5 * x_scaled ** 2)
        elif self.wavelet_type == 'meyer':
            # Meyer 小波实现
            pi = math.pi
            v = torch.abs(x_scaled)
            wavelet = torch.sin(pi * v) * self.meyer_aux(v)
        elif self.wavelet_type == 'shannon':
            # Shannon 小波实现
            pi = math.pi
            sinc = torch.sinc(x_scaled / pi)
            window = torch.hamming_window(
                x_scaled.size(-1), periodic=False, dtype=x_scaled.dtype, device=x_scaled.device
            )
            wavelet = sinc * window
        else:
            raise ValueError(f"Unsupported wavelet type: {self.wavelet_type}")

        # 将 wavelet_weights 扩展为形状 (1, out_features, in_features)
        wavelet_weights_expanded = self.wavelet_weights.unsqueeze(0)

        # 计算加权的小波输出
        wavelet_output = (wavelet * wavelet_weights_expanded).sum(dim=2)  # (batch_size, out_features)

        return wavelet_output

    def meyer_aux(self, v):
        """
        Meyer 小波的辅助函数。

        参数:
            v (torch.Tensor): 输入张量

        返回:
            torch.Tensor: 辅助函数的输出
        """
        pi = math.pi

        def nu(t):
            return t ** 4 * (35 - 84 * t + 70 * t ** 2 - 20 * t ** 3)

        cond1 = v <= 0.5
        cond2 = (v > 0.5) & (v < 1.0)

        result = torch.zeros_like(v)
        result[cond1] = 1.0
        result[cond2] = torch.cos(pi / 2 * nu(2 * v[cond2] - 1))

        return result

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

        # 计算小波变换的输出
        wavelet_output = self.wavelet_transform(x)  # (batch_size, out_features)

        # 合并基础输出和小波输出
        output = base_output + wavelet_output

        # 加上偏置项
        if self.use_bias:
            output += self.bias

        # 恢复输出张量的形状
        output = output.view(*original_shape[:-1], self.out_features)

        return output

    def regularization_loss(self, regularize_coeffs=1.0):
        """
        计算小波系数的正则化损失。

        参数:
            regularize_coeffs (float): 正则化系数。

        返回:
            torch.Tensor: 正则化损失值。
        """
        # 计算小波系数的 L2 范数
        coeffs_l2 = self.wavelet_weights.pow(2).mean()
        return regularize_coeffs * coeffs_l2

class kanWaveletConv(MessagePassing):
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
            WaveletKANLinear(
                in_channels, out_channels, 'morlet', 1.0, 1.0,base_activation=torch.nn.SiLU,use_bias=True,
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


class kanWaveletGCNNet(torch.nn.Module):
    def __init__(self, esm_embeds, drop_prob, n_output):
        super(kanWaveletGCNNet, self).__init__()
        # 初始化卷积层
        self.conv1 = kanWaveletConv(esm_embeds, 512, K=1)
        self.conv2 = kanWaveletConv(512, 256, K=2)
        self.conv3 = kanWaveletConv(256, 128, K=4)

        # LayerNorm 层
        self.ln1 = nn.LayerNorm(512)
        self.ln2 = nn.LayerNorm(256)
        self.ln3 = nn.LayerNorm(128)

        # 全连接层
        self.fc = WaveletKANLinear(128, n_output)  # n_output 是最终的类别数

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
# class WaveletKAN(torch.nn.Module):
#     def __init__(
#         self,
#         layers_hidden,
#         wavelet_type='mexican_hat',
#         scale_base=1.0,
#         scale_wavelet=1.0,
#         base_activation=torch.nn.SiLU,
#         use_bias=True,
#     ):
#         """
#         初始化 WaveletKAN 模型。
#
#         参数:
#             layers_hidden (list): 每层的输入和输出特征数列表。
#             wavelet_type (str): 小波类型，可选值有 'mexican_hat', 'morlet', 'dog', 'meyer', 'shannon'。
#             scale_base (float): 基础权重初始化时的缩放系数。
#             scale_wavelet (float): 小波系数初始化时的缩放系数。
#             base_activation (nn.Module): 基础激活函数类。
#             use_bias (bool): 是否使用偏置项。
#         """
#         super(WaveletKAN, self).__init__()
#
#         # 初始化模型层
#         self.layers = torch.nn.ModuleList()
#         for in_features, out_features in zip(layers_hidden, layers_hidden[1:]):
#             self.layers.append(
#                 WaveletKANLinear(
#                     in_features,
#                     out_features,
#                     wavelet_type=wavelet_type,
#                     scale_base=scale_base,
#                     scale_wavelet=scale_wavelet,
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



# def demo():
#     import torch
#
#     # 定义模型的隐藏层结构，每层的输入和输出维度
#     layers_hidden = [64, 128, 256, 128, 64, 32]
#
#     # 创建 WaveletKAN 模型
#     model = WaveletKAN(
#         layers_hidden=layers_hidden,
#         wavelet_type='shannon',  # 可选 'mexican_hat', 'morlet', 'dog', 'meyer', 'shannon'
#         scale_base=1.0,
#         scale_wavelet=1.0,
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
# WaveletKAN                               [32]                      --
# ├─ModuleList: 1-1                        --                        --
# │    └─WaveletKANLinear: 2-1             [128]                     32,896
# │    │    └─SiLU: 3-1                    [1, 64]                   --
# │    └─WaveletKANLinear: 2-2             [256]                     131,328
# │    │    └─SiLU: 3-2                    [1, 128]                  --
# │    └─WaveletKANLinear: 2-3             [128]                     131,200
# │    │    └─SiLU: 3-3                    [1, 256]                  --
# │    └─WaveletKANLinear: 2-4             [64]                      32,832
# │    │    └─SiLU: 3-4                    [1, 128]                  --
# │    └─WaveletKANLinear: 2-5             [32]                      8,224
# │    │    └─SiLU: 3-5                    [1, 64]                   --
# ==========================================================================================
# Total params: 336,480