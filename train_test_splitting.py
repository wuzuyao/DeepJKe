# -*- coding: utf-8 -*-
"""
Created on Wed Mar  1 11:32:18 2023
@author: amber
"""
# from config_init import get_config
# from sklearn.model_selection import KFold
# import numpy as np
# import pandas as pd
# import os
#
#
# def kfoldSplit(n_splits,samples):
#
#     '''
#     Usage
#     ----------
#     store and write the train data and test data in each fold
#     train_index and test_index are the index of samples, rather than the elements.
#     samples should be the numpy form
#     '''
#
#     all_splitted_train_samples=[]
#     all_splitted_test_samples=[]
#     kf = KFold(n_splits=n_splits,shuffle=True)
#     for i,(train_index,test_index) in enumerate(kf.split(samples)):
#         all_splitted_train_samples.append(samples[train_index])
#         all_splitted_test_samples.append(samples[test_index])
#     return all_splitted_train_samples,all_splitted_test_samples
#
#
# def generate_fold_dataset(n_splits,pos_samples_path,neg_samples_path,kfold_root_path):
#     '''
#     Usage
#     ----------
#     gnerating train_data.txt and test_data.txt for each fold
#     '''
#     pos_samples = pd.read_excel(pos_samples_path)['Ensembl'].values
#     neg_samples = pd.read_excel(neg_samples_path)['Ensembl'].values
#     splitted_pos_train_samples_bag, splitted_pos_test_samples_bag = kfoldSplit(n_splits=n_splits,samples=pos_samples)
#     splitted_neg_train_samples_bag, splitted_neg_test_samples_bag = kfoldSplit(n_splits=n_splits,samples=neg_samples)
#     for i in range(n_splits):
#         batch_pos_train_samples = splitted_pos_train_samples_bag[i].reshape(-1,1)
#         batch_neg_train_samples = splitted_neg_train_samples_bag[i].reshape(-1,1)
#         batch_train_samples = np.vstack((batch_pos_train_samples,batch_neg_train_samples))
#         batch_pos_test_samples = splitted_pos_test_samples_bag[i].reshape(-1,1)
#         batch_neg_test_samples = splitted_neg_test_samples_bag[i].reshape(-1,1)
#         batch_test_samples = np.vstack((batch_pos_test_samples,batch_neg_test_samples))
#
#         fold_dir_path = os.path.join(kfold_root_path,'fold'+str(i))
#         if os.path.exists(fold_dir_path):
#             print('fold_{}, exist ...'.format(i))
#
#         else:
#             print('fold_{} not found, making it...'.format(i))
#             os.makedirs(fold_dir_path)
#         fold_train_path = os.path.join(fold_dir_path,'train_data.txt')
#         fold_test_path = os.path.join(fold_dir_path,'test_data.txt')
#         fold_train_data_df = pd.DataFrame(batch_train_samples,columns=['Ensembl'])
#         fold_test_data_df = pd.DataFrame(batch_test_samples,columns=['Ensembl'])
#         fold_train_data_df.to_csv(fold_train_path,sep='\t',index=False)
#         fold_test_data_df.to_csv(fold_test_path,sep='\t',index=False)
#
#
#
# if __name__ == "__main__":
#     config = get_config()
#     n_splits = config.n_splits_topofallfeature
#     pos_samples_path = config.pos_samples_path_topofallfeature
#     neg_samples_path = config.neg_samples_path_topofallfeature
#     kfold_root_path = config.kfold_root_path_topofallfeature
#     generate_fold_dataset(n_splits,pos_samples_path,neg_samples_path,kfold_root_path)


#预测
# import pandas as pd
# import os
#
#
# def generate_unlabeled_dataset(unlabeled_samples_path, output_path):
#     '''
#     Usage
#     ----------
#     Generate a dataset for prediction from unlabeled samples.
#     '''
#     # 读取无标签数据
#     unlabeled_samples = pd.read_excel(unlabeled_samples_path)['Ensembl'].values
#
#     # 创建输出目录（如果不存在）
#     if not os.path.exists(output_path):
#         os.makedirs(output_path)
#
#     # 保存无标签样本到文件
#     output_file_path = os.path.join(output_path, 'unlabeled_data.txt')
#     unlabeled_data_df = pd.DataFrame(unlabeled_samples, columns=['Ensembl'])
#     unlabeled_data_df.to_csv(output_file_path, sep='\t', index=False)
#
#     print(f'Unlabeled dataset saved to {output_file_path}')
#
#
# if __name__ == "__main__":
#     # 配置参数
#     config = get_config()
#     unlabeled_samples_path = config.unlabeled_samples_path_topofallfeature
#     output_path = config.output_path_topofallfeature
#
#     # 生成无标签数据集
#     generate_unlabeled_dataset(unlabeled_samples_path, output_path)


from config_init import get_config
import numpy as np
import pandas as pd
import os


def generate_dataset(pos_samples_path, neg_samples_path, output_path):
    '''
    Usage
    ----------
    Generating a single combined dataset with positive and negative samples.
    The dataset is saved as a single file, with both positive and negative samples.
    '''
    # 读取正负样本的基因标识符（Ensembl IDs）
    pos_samples = pd.read_excel(pos_samples_path)
    neg_samples = pd.read_excel(neg_samples_path)

    # 确保读取数据没有问题
    if pos_samples.empty:
        raise ValueError(f"Positive samples file {pos_samples_path} is empty or not properly formatted.")
    if neg_samples.empty:
        raise ValueError(f"Negative samples file {neg_samples_path} is empty or not properly formatted.")

    # 提取 'Ensembl' 列
    pos_samples = pos_samples['Gene'].values
    neg_samples = neg_samples['Gene'].values

    # 确保 pos_samples 和 neg_samples 都是非空的 numpy 数组
    if pos_samples.size == 0:
        raise ValueError(f"Positive samples are empty in {pos_samples_path}.")
    if neg_samples.size == 0:
        raise ValueError(f"Negative samples are empty in {neg_samples_path}.")

    # 合并正负样本的基因标识符
    all_samples = np.concatenate((pos_samples, neg_samples), axis=0)

    # 创建一个 DataFrame 仅存储样本的基因标识符
    dataset_df = pd.DataFrame({
        'Ensembl': all_samples
    })

    # 确保输出目录存在
    if not os.path.exists(output_path):
        print(f"Output directory {output_path} does not exist, creating it...")
        os.makedirs(output_path)

    # 输出文件路径
    output_file_path = os.path.join(output_path, 'combined_data.txt')

    # 将数据保存为 tab 分隔的文本文件，不包含 index 和其他列
    dataset_df.to_csv(output_file_path, sep='\t', index=False)
    print(f"Dataset saved to {output_file_path}")


if __name__ == "__main__":
    # 从配置文件中获取路径和参数
    config = get_config()
    pos_samples_path = config.pos_samples_path_topofallfeature
    neg_samples_path = config.neg_samples_path_topofallfeature
    output_path = config.kfold_root_path_topofallfeature  # 假设你希望将数据保存到 kfold_root_path 中

    # 调用生成数据集的函数
    generate_dataset(pos_samples_path, neg_samples_path, output_path)
