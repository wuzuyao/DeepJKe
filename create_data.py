"""
@author: amber
"""
import torch




#
# # 有标签数据训练
import os
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
# import argparse
# import torch
# import esm
# import matplotlib.pyplot as plt
import matplotlib as mpl
# import pandas as pd
# from utils import *
mpl.use('Agg')
from config_init import get_config
# from esm import pretrained
# from esm.sdk.api import (
#     ESM3InferenceClient,
#     ESMProtein,
#     ESMProteinError,
#     ESMProteinTensor,
#     GenerationConfig,
#     LogitsConfig,
#     LogitsOutput,
#     SamplingConfig,
#     SamplingTrackConfig,
# )
# from esm.utils.misc import huggingfacehub_login
# import os
# import pandas as pd
# import numpy as np
# import torch
# import py3Dmol
# from esm.models.esm3 import ESM3
# from esm.sdk.api import ESMProtein, GenerationConfig
# from esm.utils.structure.protein_chain import ProteinChain
# from esm.utils.misc import huggingfacehub_login
# import os
# from scipy.spatial.distance import cdist
#
# # 设置缓存目录
#
# def trimming_fasta(fasta_seqs,trimmed_thresh):
#     trimmed_fastas = []
#     for i in range(len(fasta_seqs)):
#         fasta = fasta_seqs[i]
#         seq_len = len(fasta)
#         if seq_len > trimmed_thresh:
#             trimmed_fasta = fasta[0:trimmed_thresh]
#         else:
#             trimmed_fasta = fasta
#         trimmed_fastas.append(trimmed_fasta)
#     return trimmed_fastas
#
# # 检查CUDA设备
# print("CUDA available:", torch.cuda.is_available())
# print("CUDA device count:", torch.cuda.device_count())
# if not torch.cuda.is_available():
#     raise SystemExit("CUDA is not available. Please check your CUDA installation and GPU configuration.")
#
# if __name__ == "__main__":
#     config = get_config()
#     #get the parameters
#     species = config.species_topofallfeature
#     root_path = config.root_path_topofallfeature
#     trimmed_thresh = config.trim_thresh_topofallfeature
#     #get the directory and path
#     raw_path = os.path.join(root_path,species,'raw')
#     gene_list_path = os.path.join(root_path,species,"/datanew/ubuntu/wzy/Bingo/data/celegans/orig_sample_list/gene_list.txt")
#
#     orig_data = pd.read_csv(gene_list_path,sep='\t')
#     geneEnsembls = list(orig_data['Ensembl'].values)
#     fasta_seqs = orig_data['Fasta'].values
#     targets = list(orig_data['Target'].values)
#     trimmed_fastas = trimming_fasta(fasta_seqs,trimmed_thresh)
#     print("There exists {} samples".format(len(geneEnsembls)))
#
#     esm_data_packages = list(zip(geneEnsembls,trimmed_fastas))
#     # Load ESM-3 model
#     model = ESM3.from_pretrained("esm3_sm_open_v1").to("cuda")
#
#     for i in range(len(esm_data_packages)):
#         item = esm_data_packages[i]
#         data = []
#         data.append(item)
#         gene, fasta = data[0]
#         gene_dict = {}
#
#         protein = ESMProtein(sequence=fasta)
#         protein_tensor = model.encode(protein)
#         output = model.logits(
#             protein_tensor,
#             LogitsConfig(sequence=True, return_embeddings=True),
#         )
#
#         assert isinstance(output, LogitsOutput), f"LogitsOutput was expected but got {output}"
#         assert output.logits is not None and output.logits.sequence is not None
#         assert output.embeddings is not None
#
#         # 获取蛋白质序列长度，用于后续切片去除对应的数据
#         sequence_length = len(protein.sequence)
#
#         # 对embeddings进行切片，去除头部和尾部对应蛋白质序列长度的数据
#         embeddings = output.embeddings[1:-1]  # 去除头部和尾部各1个元素
#
#         sequence_prompt = protein.sequence
#         structure_prompt = torch.full((len(protein.sequence), 37, 3), np.nan)
#         protein_prompt = ESMProtein(sequence=sequence_prompt, coordinates=structure_prompt)
#
#         structure_prediction_config = GenerationConfig(
#             track="structure",
#             num_steps=len(protein.sequence) // 4,
#             temperature=0.7
#         )
#         structure_prediction = model.generate(protein_prompt, structure_prediction_config)
#
#         # 保存三级结构预测结果为pandas DataFrame
#         pdb_str_structure = structure_prediction.to_protein_chain().to_pdb_string()
#
#         # 将PDB字符串按行拆分为列表
#         pdb_lines_structure = pdb_str_structure.splitlines()
#
#         # 三字母代码到单字母代码的映射字典
#         three_to_one = {
#             "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
#             "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
#             "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
#             "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y"
#         }
#         # 过滤并清理PDB数据
#         cleaned_lines = []
#         coordinates = []
#         amino_acids = []
#         for line in pdb_lines_structure:
#             columns = line.split()
#             if len(columns) >= 11:
#                 atom_type = columns[2]  # 原子类型列
#                 if atom_type not in ['N', 'C', 'O']:  # 过滤掉 N、C、O 类型的原子
#                     # 获取三字母的氨基酸并替换为单字母
#                     amino_acid = columns[3]  # 假设氨基酸在第四列
#                     single_letter = three_to_one.get(amino_acid, amino_acid)  # 替换为单字母
#                     columns[3] = single_letter  # 更新氨基酸为单字母
#                     cleaned_line = ' '.join(columns[2:])  # 删除ATOM列和序号列，只保留后面的数据
#                     cleaned_lines.append(cleaned_line)
#                     try:
#                         x, y, z = map(float, columns[6:9])  # 获取坐标
#                         coordinates.append([x, y, z])
#                     except ValueError as e:
#                         # 如果转换失败，打印警告并跳过当前行
#                         print(f"Warning: Could not convert coordinates for line: {line}")
#                         continue  # 跳过当前循环，继续处理下一个数据
#
#         coordinates = np.array(coordinates)
#
#         # 计算氨基酸之间的距离矩阵
#         distances = cdist(coordinates, coordinates)
#
#         # 计算接触概率矩阵
#         # 使用距离的反函数来表示接触概率，距离小于某个阈值认为是接触
#         threshold_distance = 8.0  # 设定一个阈值，小于8Å认为是接触
#         contact_probability = np.exp(-distances / threshold_distance)
#
#         # 将contact_probability转换为PyTorch张量
#         contact_probability = torch.tensor(contact_probability, dtype=torch.float32)
#
#         # feed those items into the gene dict
#         gene_dict['gene_ensembl'] = gene
#         gene_dict['feature_representation'] = embeddings
#         gene_dict['cmap'] = contact_probability
#         gene_dict['target'] = targets[i]
#         file_name = gene + ".pt"
#         file_path = os.path.join(raw_path,file_name)
#         torch.save(gene_dict,file_path)
#         print('Transforming---'+ gene + '---is over!')










#分批次
import os
import torch
import numpy as np
from esm.models.esm3 import ESM3
from esm.sdk.api import ESMProtein, LogitsConfig, GenerationConfig
import pandas as pd

# 设置环境变量
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # 优化 GPU 内存分配

# 检查CUDA设备
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available. Please check your CUDA installation and GPU configuration.")



import torch
from esm.models.esm3 import ESM3

# ==================== 模型加载开始 ====================
print("正在初始化 ESM3 模型...")

# ✅ 直接使用官方推荐的 from_pretrained 接口
# 它会自动在底层帮你把空架构（层数、注意力头等）搭建好，并加载权重。
model = ESM3.from_pretrained("esm3_sm_open_v1").to("cuda")

# 开启推理模式
model.eval()

print("✅ ESM3 模型成功加载并准备完毕！")
# 加载模型
# import torch
# from esm.models.esm3 import ESM3  # 保持导入（如果你的 esm 包是这个路径）
#
# # 直接加载保存的完整模型实例
# model = torch.load("/datanew/wuzuyao/model/esm3_sm_open_v1.pth", map_location="cuda")
# # 如果加载后不是在 cuda 上，可以再 .to("cuda")，但 torch.load 时已指定 map_location 更好
# # model = model.to("cuda")  # 可选，如果需要确认
#
# print("Model loaded from local .pth file successfully!")

def trimming_fasta(fasta_seqs, trimmed_thresh):
    trimmed_fastas = []
    for fasta in fasta_seqs:
        seq_len = len(fasta)
        if seq_len > trimmed_thresh:
            trimmed_fasta = fasta[:trimmed_thresh]  # 截取前 trimmed_thresh 个残基
        else:
            trimmed_fasta = fasta
        trimmed_fastas.append(trimmed_fasta)
    return trimmed_fastas

def process_protein(gene, fasta, target, raw_path):
    # 检查文件是否已经存在
    file_name = f"{gene}.pt"
    file_path = os.path.join(raw_path, file_name)
    if os.path.exists(file_path):
        print(f"File {file_name} already exists. Skipping...")
        return

    gene_dict = {}

    try:
        # 使用模型进行推理
        with torch.no_grad(), torch.amp.autocast(device_type='cuda', enabled=True):
            # 创建蛋白质提示
            protein_prompt = ESMProtein(sequence=fasta)

            # 生成三级结构
            structure_prediction = model.generate(
                protein_prompt,
                GenerationConfig(track="structure", num_steps=len(fasta) // 8, temperature=0.7),
            )

            # 生成二级结构
            secondary_structure_prediction = model.generate(
                protein_prompt,
                GenerationConfig(track="secondary_structure", num_steps=len(fasta) // 8, temperature=0.7),
            )

            # 生成 SASA
            sasa_prediction = model.generate(
                protein_prompt,
                GenerationConfig(track="sasa", num_steps=len(fasta) // 8, temperature=0.7),
            )

            # 提取预测结果
            tertiary_structure = structure_prediction.coordinates  # 三级结构坐标，形状: (L, 37, 3)
            secondary_structure = secondary_structure_prediction.secondary_structure  # 二级结构预测，形状: (L,)
            sasa = sasa_prediction.sasa  # SASA 预测，形状: (L,)

            # 获取 embeddings
            protein_tensor = model.encode(protein_prompt)
            logits_output = model.logits(
                protein_tensor, LogitsConfig(sequence=True, return_embeddings=True)
            )
            embeddings = logits_output.embeddings  # 形状: (1, L, D)

            # 去掉 embeddings 的批量维度和首尾残基
            optimal_embeddings = embeddings.squeeze(0)[1:-1, :]  # 形状: (L-2, D)

            # 将二级结构转换为数值编码
            ss_mapping = {
                'H': 0,  # α-螺旋
                'B': 1,  # β-桥
                'E': 2,  # β-折叠
                'G': 3,  # 3-螺旋
                'I': 4,  # π-螺旋
                'T': 5,  # 转角
                'S': 6,  # 弯曲
                'C': 7,  # 无规则卷曲
            }
            secondary_structure = np.array([ss_mapping[ss] for ss in secondary_structure])  # 形状: (L,)

            # 将二级结构、SASA 和 embeddings 融合为点特征矩阵
            secondary_structure = torch.tensor(secondary_structure, device="cuda").unsqueeze(1)  # 形状: (L, 1)
            sasa = torch.tensor(sasa, device="cuda").unsqueeze(1)  # 形状: (L, 1)
            optimal_embeddings = optimal_embeddings.to("cuda")  # 形状: (L-2, D)

            # 拼接特征
            feature_matrix = torch.cat([optimal_embeddings, secondary_structure, sasa], dim=1)  # 形状: (L-2, D + 2)

            # 计算接触图的概率矩阵
            def compute_contact_probability_matrix(coordinates, threshold=8.0):
                """
                计算蛋白质接触图的概率矩阵。
                :param coordinates: 三级结构坐标，形状为 (L, 37, 3)
                :param threshold: 接触距离阈值（单位：Å）
                :return: 接触概率矩阵，形状为 (L, L)
                """
                L = coordinates.shape[0]
                contact_matrix = np.zeros((L, L), dtype=float)

                # 计算每个残基的 C-alpha 原子之间的距离
                for i in range(L):
                    for j in range(i + 1, L):
                        dist = np.linalg.norm(coordinates[i, 1] - coordinates[j, 1])  # C-alpha 原子是第 1 个原子
                        # 使用 sigmoid 函数将距离转换为概率
                        contact_matrix[i, j] = 1 / (1 + np.exp((dist - threshold) / 2))  # 概率值
                        contact_matrix[j, i] = contact_matrix[i, j]  # 对称矩阵
                return contact_matrix

            contact_prob_matrix = compute_contact_probability_matrix(tertiary_structure)

            # 将 feature_matrix 和 contact_prob_matrix 转换为 float16
            feature_matrix = feature_matrix.half()  # 转换为 float16
            contact_prob_matrix = contact_prob_matrix.astype(np.float16)  # 转换为 float16

            # 保存结果
            gene_dict['gene_ensembl'] = gene
            gene_dict['feature_representation'] = feature_matrix
            gene_dict['cmap'] = contact_prob_matrix
            gene_dict['target'] = target

            # 保存为文件
            torch.save(gene_dict, file_path)
            print(f"Transforming---{gene}---is over!")
    finally:
        torch.cuda.empty_cache()  # 释放 GPU 内存

# 主函数
if __name__ == "__main__":
    # 加载配置和数据
    config = get_config()
    species = config.species_topofallfeature
    root_path = config.root_path_topofallfeature
    trimmed_thresh = config.trim_thresh_topofallfeature
    raw_path = os.path.join(root_path, species, 'raw')
    gene_list_path = os.path.join("/datanew/wuzuyao/Bingo/data/pubmed/orig_sample_list/Goat_gene_list.txt")

    # 确保输出目录存在
    os.makedirs(raw_path, exist_ok=True)

    # 读取基因列表
    orig_data = pd.read_csv(gene_list_path, sep='\t')
    geneEnsembls = orig_data['Ensembl'].values
    fasta_seqs = orig_data['Fasta'].values
    targets = orig_data['Target'].values

    # 截取 fasta 序列
    trimmed_fastas = trimming_fasta(fasta_seqs, trimmed_thresh)

    # 处理每个蛋白质
    for gene, fasta, target in zip(geneEnsembls, trimmed_fastas, targets):
        process_protein(gene, fasta, target, raw_path)

















#无标签数据预测
# import os
#
# os.environ["MKL_NUM_THREADS"] = "1"
# os.environ["NUMEXPR_NUM_THREADS"] = "1"
# os.environ["OMP_NUM_THREADS"] = "1"
# import argparse
# import torch
# import esm
# import matplotlib.pyplot as plt
# import matplotlib as mpl
# import pandas as pd
# from utils import *
#
# mpl.use('Agg')
# from config_init import get_config
# from esm import pretrained
#
# # 设置缓存目录
#
# model_path = r'/home/ubuntu/wzy/model/esm2_t33_650M_UR50D.pt'
# model = torch.load(model_path)
#
# """
# generate gene dict for each gene, with the format like:
# gene_dict: {'gene_ensembl:'str,'feature_representation:'tensor,'cmap:'tensor,'target：',target}
# root_path: dir for kfold_model_saving those pt files
# data_path: data list we want to transform
# """
#
#
# def trimming_fasta(fasta_seqs, trimmed_thresh):
#     trimmed_fastas = []
#     for i in range(len(fasta_seqs)):
#         fasta = fasta_seqs[i]
#         seq_len = len(fasta)
#         if seq_len > trimmed_thresh:
#             trimmed_fasta = fasta[0:trimmed_thresh]
#         else:
#             trimmed_fasta = fasta
#         trimmed_fastas.append(trimmed_fasta)
#     return trimmed_fastas
#
#
# # 检查CUDA设备
# print("CUDA available:", torch.cuda.is_available())
# print("CUDA device count:", torch.cuda.device_count())
# if not torch.cuda.is_available():
#     raise SystemExit("CUDA is not available. Please check your CUDA installation and GPU configuration.")
#
# if __name__ == "__main__":
#     config = get_config()
#     # get the parameters
#     species = config.species_topofallfeature
#     root_path = config.root_path_topofallfeature
#     trimmed_thresh = config.trim_thresh_topofallfeature
#     # get the directory and path
#     raw_path = os.path.join(root_path, species, 'raw')
#     gene_list_path = os.path.join(root_path, species,
#                                   "/datanew/ubuntu/wzy/Bingo/data/Capra_hircus_goat/orig_sample_list/capra_hircusl_genes.txt")
#
#     orig_data = pd.read_csv(gene_list_path, sep='\t')
#     geneEnsembls = list(orig_data['Ensembl'].values)
#     fasta_seqs = orig_data['Fasta'].values
#     # targets = list(orig_data['Target'].values)
#     trimmed_fastas = trimming_fasta(fasta_seqs, trimmed_thresh)
#     print("There exists {} samples".format(len(geneEnsembls)))
#
#     esm_data_packages = list(zip(geneEnsembls, trimmed_fastas))
#     # Load ESM-2 model
#     model_path = r'/home/ubuntu/wzy/model/esm2_t33_650M_UR50D.pt'
#     model = torch.load(model_path)
#     model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
#     model = model.to('cuda')  # 将模型移动到GPU
#     batch_converter = alphabet.get_batch_converter()
#     model.eval()  # disables dropout for deterministic results
#     for i in range(len(esm_data_packages)):
#         item = esm_data_packages[i]
#         data = []
#         data.append(item)
#         gene_dict = {}
#         gene, fasta, token = batch_converter(data)  # gene: list; fasta:list, token:tensor
#
#         # 将数据转移到GPU
#         token = token.to('cuda')
#
#         with torch.no_grad():
#             results = model(token, repr_layers=[33], return_contacts=True)
#         representations = results['representations'][33].squeeze(0)[1:-1, :]
#         contact_map = results['contacts'].squeeze(0)
#         # feed those items into the gene dict
#         gene_dict['gene_ensembl'] = gene[0]
#         gene_dict['feature_representation'] = representations
#         gene_dict['cmap'] = contact_map
#         # gene_dict['target'] = targets[i]
#         file_name = gene[0] + ".pt"
#         file_path = os.path.join(raw_path, file_name)
#         torch.save(gene_dict, file_path)
#         print('Transforming---' + gene[0] + '---is over!')