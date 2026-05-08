import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Sequential, Linear, ReLU
from torch_geometric.nn import GATConv
from torch_geometric.nn import global_max_pool as gmp


# GAT model
class GATNet(torch.nn.Module):
    def __init__(self, esm_embeds, n_heads, drop_prob, n_output):
        super(GATNet, self).__init__()
        # gatconv layer
        self.drop_prob = drop_prob
        self.gcn1 = GATConv(esm_embeds, esm_embeds, heads=n_heads, dropout=drop_prob)
        self.gcn2 = GATConv(esm_embeds * n_heads, esm_embeds, dropout=self.drop_prob)
        self.fc_g1 = nn.Linear(esm_embeds, 16)
        self.fc_g2 = nn.Linear(16, n_output)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(self.drop_prob)

        # 添加用于对比学习的预测头 (Predictor)
        # 优化：在 16 维的隐藏特征空间上进行对比，而不是在 1 维的分类输出上
        self.predictor = nn.Sequential(
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Linear(16, 16)
        )

    def permute(self, batch_data, drop_edge_rate=0.1):
        """随机丢弃接触图(cmap)中的边，生成扰动图"""
        edge_index = batch_data.edge_index

        # 确保随机掩码和 edge_index 在同一个设备(CPU/GPU)上，避免报错
        device = edge_index.device
        mask = torch.rand(edge_index.size(1), device=device) > drop_edge_rate
        permuted_edge_index = edge_index[:, mask]

        # 返回一个具有扰动结构的新 batch 数据
        permuted_data = batch_data.clone()
        permuted_data.edge_index = permuted_edge_index
        return permuted_data

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = F.dropout(x, p=self.drop_prob, training=self.training)
        x = F.elu(self.gcn1(x, edge_index))
        x = F.dropout(x, p=self.drop_prob, training=self.training)
        x = self.gcn2(x, edge_index)
        x = self.relu(x)
        x = gmp(x, batch)  # global max pooling

        # 提取 16 维的高阶特征 (emb)，专门用于自监督对比学习
        emb = self.fc_g1(x)

        x = self.relu(emb)
        out = self.fc_g2(x)  # 最终的分类预测结果 (n_output 维)

        # 同时返回：分类预测结果 和 高阶特征
        return out, emb

 
    