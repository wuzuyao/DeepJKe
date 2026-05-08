"""
@author: amber
"""
#有标签训练数据
import os
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import pandas as pd
import torch
from torch_geometric.data import Dataset, Data,InMemoryDataset
from utils import *
from config_init import get_config
import gc

class ProteinGraphDataset(InMemoryDataset):
    def __init__(self,root='/tmp',transform=None,pre_transform=None,gene_list=None,mode=None,ratio=None,raw_data_path=None):
        super(ProteinGraphDataset,self).__init__(root,transform,pre_transform)
        self.mode = mode
        if os.path.isfile(self.processed_paths[0]):
            print('Pre-processed data found: {}, loading ...'.format(self.processed_paths[0]))
            #self.data, self.slices = torch.load(self.processed_paths[0], weights_only=True)

            # ✅ 修改后的代码，明确添加 weights_only=False
            self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)
        else:
            print('Pre-processed data {} not found, doing pre-processing...'.format(self.processed_paths[0]))
            self.process(gene_list,ratio,raw_data_path)
            #self.data, self.slices = torch.load(self.processed_paths[0], weights_only=True)

            self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_file_names(self):
        pass

    @property
    def processed_file_names(self):
        return [self.mode+'.pt']

    def download(self):
        pass

    def _download(self):
        pass

    def _process(self):
        if not os.path.exists(self.processed_dir):
            os.makedirs(self.processed_dir)

    def process(self, gene_list, ratio, raw_data_path):
        data_list = []
        data_len = len(gene_list)
        for i in range(data_len):
            print('Converting gene to graph: {}/{}'.format(i + 1, data_len))
            g_item = gene_list[i]
            node_features, edge_index, target = self._get_geometric_input(g_item, ratio, raw_data_path)

            # 确保 edge_index 是二维张量，形状为 [2, num_edges]
            if edge_index.dim() == 1:
                edge_index = edge_index.view(2, -1)
            elif edge_index.shape[0] != 2:
                edge_index = edge_index.transpose(1, 0)

            GCNData = Data(x=node_features, edge_index=edge_index, y=torch.FloatTensor([target]))
            data_list.append(GCNData)

            # 每 100 个图清理一次 GPU 缓存
            # if i % 100 == 0 and torch.cuda.is_available():
            #     torch.cuda.empty_cache()

        print("Graph construction done. Saving to file.")
        print("Data list for PyTorch Geometric:", data_list)

        if self.pre_filter is not None:
            data_list = [data for data in data_list if self.pre_filter(data)]
        if self.pre_transform is not None:
            data_list = [self.pre_transform(data) for data in data_list]

        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])

    def _get_geometric_input(self, g_item, ratio, raw_data_path):
        g_path = g_item + '.pt'
        raw_gene_path = os.path.join(raw_data_path, g_path)
        raw_data = load_pt(raw_gene_path)

        # ✅ 修改：去掉 .to(device)，让数据集保存在普通内存中
        all_features = torch.tensor(raw_data['feature_representation'], dtype=torch.float).clone().detach()
        contact_map = torch.tensor(raw_data['cmap'], dtype=torch.float).clone().detach()
        target = torch.tensor(raw_data['target'], dtype=torch.float).clone().detach()

        node_features, edge_index = cmap2graph(all_features, contact_map, ratio=ratio)

        return node_features, edge_index, target


if __name__ == "__main__":
    config = get_config()
    n_splits = config.n_splits_topofallfeature
    root_path = config.kfold_root_path_topofallfeature            #/home/amber/BioESMGNN_v2/data/celegans/kfold_splitted_data/
    raw_data_path = config.raw_data_path_topofallfeature          #/home/amber/BioESMGNN_v2/data/celegans/raw/
    ratio = config.ratio_topofallfeature

    for i in range(n_splits):
        print('fold:', i)
        fold_root_path = os.path.join(root_path, 'fold' + str(i))
        train_data_path = os.path.join(fold_root_path, 'train_data.txt')
        test_data_path = os.path.join(fold_root_path, 'test_data.txt')

        train_list = pd.read_csv(train_data_path, sep='\t', index_col=False)['Ensembl'].tolist()
        test_list = pd.read_csv(test_data_path, sep='\t', index_col=False)['Ensembl'].tolist()

        train_data = ProteinGraphDataset(root=fold_root_path, gene_list=train_list, mode="train", ratio=ratio,
                                         raw_data_path=raw_data_path)
        test_data = ProteinGraphDataset(root=fold_root_path, gene_list=test_list, mode="test", ratio=ratio,
                                        raw_data_path=raw_data_path)

        # ==========================================
        # 新增：强制释放当前 fold 的缓存，防止 OOM
        # ==========================================
        del train_data
        del test_data
        gc.collect()  # 强制 Python 清理被废弃的内存变量
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # 强制 PyTorch 释放占用的 GPU 显存

    # 在每个 fold 结束时清理缓存
    #     if torch.cuda.is_available():
    #         torch.cuda.empty_cache()  # 清理 GPU 缓存
    #     gc.collect()  # 清理 Python 的内存缓存
    #     print(f"Cleared all caches after fold {i}.")



#无标签预测数据
# import os
# os.environ["MKL_NUM_THREADS"] = "1"
# os.environ["NUMEXPR_NUM_THREADS"] = "1"
# os.environ["OMP_NUM_THREADS"] = "1"
# import pandas as pd
# import torch
# from torch_geometric.data import Dataset, Data,InMemoryDataset
# from utils import *
# from config_init import get_config
#
#
# class ProteinGraphDataset(InMemoryDataset):
#     def __init__(self,root='/tmp',transform=None,pre_transform=None,gene_list=None,mode=None,ratio=None,raw_data_path=None):
#         super(ProteinGraphDataset,self).__init__(root,transform,pre_transform)
#         self.mode = mode
#         if os.path.isfile(self.processed_paths[0]):
#             print('Pre-processed data found: {}, loading ...'.format(self.processed_paths[0]))
#             self.data, self.slices = torch.load(self.processed_paths[0])
#         else:
#             print('Pre-processed data {} not found, doing pre-processing...'.format(self.processed_paths[0]))
#             self.process(gene_list,ratio,raw_data_path)
#             self.data, self.slices = torch.load(self.processed_paths[0])
#
#     @property
#     def raw_file_names(self):
#         pass
#
#     @property
#     def processed_file_names(self):
#         return [self.mode+'.pt']
#
#     def download(self):
#         pass
#
#     def _download(self):
#         pass
#
#     def _process(self):
#         if not os.path.exists(self.processed_dir):
#             os.makedirs(self.processed_dir)
#
#     def process(self,gene_list,ratio,raw_data_path):
#         data_list = []
#         data_len = len(gene_list)
#         for i in range(data_len):
#             print('Converting gene to graph: {}/{}'.format(i+1, data_len))
#             g_item = gene_list[i]
#             node_features, edge_index= self._get_geometric_input(g_item,ratio,raw_data_path)#,target
#             GCNData = Data(x=node_features, edge_index=torch.LongTensor(edge_index).transpose(1,0))#,y=torch.FloatTensor([target])
#             data_list.append(GCNData)
#             # 清理 GPU 缓存
#             if i % 100 == 0:  # 清理缓存的频率可以根据需要调整
#                 torch.cuda.empty_cache()
#         print("Graph construction done. Saving to file.")
#         print("data list for pytorch geometric:",data_list)
#         if self.pre_filter is not None:
#            data_list = [data for data in data_list if self.pre_filter(data)]
#         if self.pre_transform is not None:
#            data_list = [self.pre_transform(data) for data in data_list]
#         data, slices = self.collate(data_list)
#         torch.save((data, slices), self.processed_paths[0])
#
#     def _get_geometric_input(self,g_item,ratio,raw_data_path):
#         g_path = g_item + '.pt'
#         raw_gene_path = os.path.join(raw_data_path,g_path)
#         raw_data = load_pt(raw_gene_path)
#
#         # 将 NumPy 数组转换为张量，并移动到 GPU
#         all_features = torch.tensor(raw_data['feature_representation'], dtype=torch.float).clone().detach().to(device)
#         contact_map = torch.tensor(raw_data['cmap'], dtype=torch.float).clone().detach().to(device)
#         # target = torch.tensor(raw_data['target'], dtype=torch.float).clone().detach().to(device)
#
#
#         node_features, edge_index = cmap2graph(all_features,contact_map,ratio=ratio)
#         return node_features, edge_index
#
#
# if __name__ == "__main__":
#     config = get_config()
#     n_splits = config.n_splits_topofallfeature
#     root_path = config.kfold_root_path_topofallfeature            #/home/amber/BioESMGNN_v2/data/celegans/kfold_splitted_data/
#     raw_data_path = config.raw_data_path_topofallfeature          #/home/amber/BioESMGNN_v2/data/celegans/raw/
#     ratio = config.ratio_topofallfeature
#
#     for i in range(n_splits):
#         print('fold:',i)
#         fold_root_path = os.path.join(root_path,'fold'+str(i))
#         real_data_path = os.path.join(fold_root_path,'capra_hircusl_genes.txt')
#         # test_data_path = os.path.join(fold_root_path,'test_data.txt')
#
#         real_list = pd.read_csv( real_data_path,sep='\t',index_col=False)['Ensembl'].tolist()
#         # test_list = pd.read_csv(test_data_path,sep='\t',index_col=False)['Ensembl'].tolist()
#
#         train_data = ProteinGraphDataset(root=fold_root_path,gene_list=real_list,mode="train",ratio=ratio,raw_data_path=raw_data_path)
#         # test_data = ProteinGraphDataset(root=fold_root_path,gene_list=test_list,mode="test",ratio=ratio,raw_data_path=raw_data_path)
#



# class ProteinGraphDataset(InMemoryDataset):
#     def __init__(self, root='/tmp', transform=None, pre_transform=None, gene_list=None, mode=None, ratio=None, raw_data_path=None):
#         super(ProteinGraphDataset, self).__init__(root, transform, pre_transform)
#         self.mode = mode  # 初始化 mode 属性
#         self.gene_list = gene_list
#         self.ratio = ratio
#         self.raw_data_path = raw_data_path
#         if os.path.isfile(self.processed_paths[0]):
#             print('Pre-processed data found: {}, loading ...'.format(self.processed_paths[0]))
#             self.data, self.slices = torch.load(self.processed_paths[0])
#         else:
#             print('Pre-processed data {} not found, doing pre-processing...'.format(self.processed_paths[0]))
#             self.process(gene_list, ratio, raw_data_path)
#             self.data, self.slices = torch.load(self.processed_paths[0])
#
#             super(ProteinGraphDataset, self).__init__(root, transform, pre_transform)
#
#     @property
#     def processed_file_names(self):
#         return [self.mode + '.pt']
#
#     def process(self, gene_list, ratio, raw_data_path):
#         data_list = []
#         data_len = len(gene_list)
#         for i in range(data_len):
#             print('Converting gene to graph: {}/{}'.format(i + 1, data_len))
#             g_item = gene_list[i]
#             node_features, edge_index, target = self._get_geometric_input(g_item, ratio, raw_data_path)
#
#             if self.mode == "train":
#                 GCNData = Data(x=node_features, edge_index=torch.LongTensor(edge_index).transpose(1, 0), y=torch.FloatTensor([target]))
#             else:  # mode == "predict" for unlabeled data
#                 GCNData = Data(x=node_features, edge_index=torch.LongTensor(edge_index).transpose(1, 0))
#
#             data_list.append(GCNData)
#
#             # 清理 GPU 缓存
#             if i % 100 == 0:
#                 torch.cuda.empty_cache()
#
#         print("Graph construction done. Saving to file.")
#         print("data list for pytorch geometric:", data_list)
#         if self.pre_filter is not None:
#             data_list = [data for data in data_list if self.pre_filter(data)]
#         if self.pre_transform is not None:
#             data_list = [self.pre_transform(data) for data in data_list]
#         data, slices = self.collate(data_list)
#         torch.save((data, slices), self.processed_paths[0])
#
#     def _get_geometric_input(self, g_item, ratio, raw_data_path):
#         g_path = g_item + '.pt'
#         raw_gene_path = os.path.join(raw_data_path, g_path)
#         raw_data = load_pt(raw_gene_path)
#
#         all_features = torch.tensor(raw_data['feature_representation'], dtype=torch.float).clone().detach().to(device)
#         contact_map = torch.tensor(raw_data['cmap'], dtype=torch.float).clone().detach().to(device)
#
#         node_features, edge_index = cmap2graph(all_features, contact_map, ratio=ratio)
#         target = raw_data.get('target', None)  # Get target only if it exists
#         return node_features, edge_index, target
#
#
# if __name__ == "__main__":
#     config = get_config()
#     root_path = config.kfold_root_path_topofallfeature
#     raw_data_path = config.raw_data_path_topofallfeature
#     ratio = config.ratio_topofallfeature
#
#     # 直接指定要处理的基因列表
#     real_data_path = os.path.join(root_path, 'capra_hircusl_genes.txt')
#     real_list = pd.read_csv(real_data_path, sep='\t', index_col=False)['Ensembl'].tolist()
#
#     # 生成训练集
#     # train_data = ProteinGraphDataset(root=root_path, gene_list=real_list, mode="train", ratio=ratio, raw_data_path=raw_data_path)
#
#     # 生成无标签数据集
#     unlabeled_list = real_list  # 这里可以替换成你实际的无标签基因列表
#     predict_data = ProteinGraphDataset(root=root_path, gene_list=unlabeled_list, mode="predict", ratio=ratio, raw_data_path=raw_data_path)
#
#     print("Training and prediction datasets created.")


# import os
# import pandas as pd
# import torch
# from torch_geometric.data import InMemoryDataset, Data
# from utils import *
# from config_init import get_config
#
#
# class ProteinGraphDataset(InMemoryDataset):
#     def __init__(self, root='/tmp', transform=None, pre_transform=None, gene_list=None, ratio=None, raw_data_path=None):
#         super(ProteinGraphDataset, self).__init__(root, transform, pre_transform)
#         if os.path.isfile(self.processed_paths[0]):
#             print(f'Pre-processed data found: {self.processed_paths[0]}, loading ...')
#             #self.data, self.slices = torch.load(self.processed_paths[0])
#             self.data, self.slices = torch.load(self.processed_paths[0], weights_only=True)
#
#         else:
#             print(f'Pre-processed data {self.processed_paths[0]} not found, doing pre-processing...')
#             self.process(gene_list, ratio, raw_data_path)
#             #self.data, self.slices = torch.load(self.processed_paths[0])
#             self.data, self.slices = torch.load(self.processed_paths[0], weights_only=True)
#
#     @property
#     def raw_file_names(self):
#         pass
#
#     @property
#     def processed_file_names(self):
#         return ['data.pt']
#
#     def download(self):
#         pass
#
#     def _download(self):
#         pass
#
#     def _process(self):
#         if not os.path.exists(self.processed_dir):
#             os.makedirs(self.processed_dir)
#
#     def process(self, gene_list, ratio, raw_data_path):
#         data_list = []
#         data_len = len(gene_list)
#         for i in range(data_len):
#             print(f'Converting gene to graph: {i + 1}/{data_len}')
#             g_item = gene_list[i]
#             node_features, edge_index, target = self._get_geometric_input(g_item, ratio, raw_data_path)
#             GCNData = Data(x=node_features, edge_index=torch.LongTensor(edge_index).transpose(1, 0),
#                            y=torch.FloatTensor([target]))
#             data_list.append(GCNData)
#             # 清理 GPU 缓存
#             if i % 100 == 0:  # 清理缓存的频率可以根据需要调整
#                 torch.cuda.empty_cache()
#         print("Graph construction done. Saving to file.")
#         if self.pre_filter is not None:
#             data_list = [data for data in data_list if self.pre_filter(data)]
#         if self.pre_transform is not None:
#             data_list = [self.pre_transform(data) for data in data_list]
#         data, slices = self.collate(data_list)
#         torch.save((data, slices), self.processed_paths[0])
#
#     def _get_geometric_input(self, g_item, ratio, raw_data_path):
#         g_path = g_item + '.pt'
#         raw_gene_path = os.path.join(raw_data_path, g_path)
#         raw_data = load_pt(raw_gene_path)
#
#         # 将 NumPy 数组转换为张量，并移动到 GPU
#         all_features = torch.tensor(raw_data['feature_representation'], dtype=torch.float).clone().detach().to(device)
#         contact_map = torch.tensor(raw_data['cmap'], dtype=torch.float).clone().detach().to(device)
#         target = torch.tensor(raw_data['target'], dtype=torch.float).clone().detach().to(device)
#
#         node_features, edge_index = cmap2graph(all_features, contact_map, ratio=ratio)
#         return node_features, edge_index, target
#
#
# if __name__ == "__main__":
#     config = get_config()
#
#     # 配置路径和参数
#     root_path = config.kfold_root_path_topofallfeature  # 用于存储数据集的根路径
#     raw_data_path = config.raw_data_path_topofallfeature  # 原始数据路径
#     ratio = config.ratio_topofallfeature  # 数据处理中的比例（可能用于邻接矩阵等的采样）
#
#     # 读取整个数据集（不再区分 fold）
#     data_path = os.path.join(root_path, 'combined_data.txt')  # 假设数据文件名为 all_data.txt
#     gene_list = pd.read_csv(data_path, sep='\t', index_col=False)['Gene'].tolist()  # 从文件中读取基因列表
#
#     # 创建一个数据集
#     protein_data = ProteinGraphDataset(root=root_path, gene_list=gene_list, ratio=ratio, raw_data_path=raw_data_path)
#
#     print(f'Dataset created with {len(protein_data)} graphs.')
