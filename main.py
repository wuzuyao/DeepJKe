







import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from models.gcn import GCNNet
from models.gat import GATNet
from models.sageconv import SAGENet
from models.gnn_model import GNNModel
from models.kangcn import kanGCNNet
from models.kangat import kanGATNet
from kan.ChebyKAN import ChebykanGCNNet
from kan.FourierKAN import  FourierkanGCNNet
from kan.JacobiKAN import JacobikanGCNNet
from kan.KAN import KanGCNNet
from kan.TaylorKAN import TaylorkanGCNNet
from kan.WaveletKAN import kanWaveletGCNNet
from models.fgm import FGM_GCN, FGM_GAT,FGM_SAGE ,FGM_KANGCN
from utils import *
import os
from protein2graph import ProteinGraphDataset
from torch_geometric.loader import DataLoader
from config_init import get_config
torch.cuda.manual_seed(1029)
torch.manual_seed(1029)
from utils import get_metric, cmap2graph, flatten, load_pt
import torch.nn.functional as F

import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0, reduction='mean'):
        """
        alpha: 用于平衡正负样本比例 (因为正样本极少，所以赋予较高的权重如 0.75 或 0.8)
        gamma: 专注于难分样本的程度 (常用 2.0)
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss) # 预测概率
        F_loss = self.alpha * (1-pt)**self.gamma * BCE_loss

        if self.reduction == 'mean':
            return torch.mean(F_loss)
        elif self.reduction == 'sum':
            return torch.sum(F_loss)
        else:
            return F_loss


def get_poisson_soft_labels(embeddings, labels, T=10):
    B = embeddings.size(0)
    if B <= 1:
        return labels.float()

    embeddings = F.normalize(embeddings, p=2, dim=-1)
    sim_matrix = torch.matmul(embeddings, embeddings.t())

    # 【优化点1】：将锐化系数从 10 提升到 15，让相似的蛋白质特征靠得更紧，差异大的推得更开
    W = torch.exp((sim_matrix - 1) * 15)

    mask = 1 - torch.eye(B, device=embeddings.device)
    W = W * mask

    D_diag = torch.clamp(W.sum(dim=-1), min=1e-8)
    D_inv = torch.diag(1.0 / D_diag)
    L = torch.diag(D_diag) - W

    F_mat = torch.zeros(B, 2, device=embeddings.device)
    F_mat[torch.arange(B), labels.long()] = 1.0
    y_bar = F_mat.mean(dim=0)
    B_mat = F_mat - y_bar.unsqueeze(0)

    U = torch.zeros_like(F_mat)
    for _ in range(T):
        U = U + torch.matmul(D_inv, B_mat - torch.matmul(L, U))

    U_prob = U.softmax(dim=-1)[:, 1]
    return U_prob


def adversarial_training(gnn_model, train_loader, device, optimizer, loss_fn, fgm_model):
    epoch_loss = 0.0
    epoch_loss_adv = 0.0
    train_num = 0.0
    gnn_model.train()

    # 【优化点2】：恢复创造最高记录的黄金权重比例
    alpha = 0.3  # 泊松软标签权重
    beta = 0.01  # IB特征压缩权重

    for train_idx, batch_train_data in enumerate(train_loader):
        batch_train_data = batch_train_data.to(device)
        batch_y = batch_train_data.y.view(-1).float()
        optimizer.zero_grad()

        out, emb = gnn_model(batch_train_data)
        out = out.view(-1)

        loss_bce = loss_fn(out, batch_y)
        poisson_soft_y = get_poisson_soft_labels(emb, batch_y)

        # 软标签损失不加 pos_weight，保持纯粹的概率分布匹配
        loss_poisson = F.binary_cross_entropy_with_logits(out, poisson_soft_y)
        loss_ib = torch.mean(torch.norm(emb, p=2, dim=1))

        # 总损失
        loss = loss_bce + alpha * loss_poisson + beta * loss_ib
        loss.backward()

        # FGM 对抗攻击
        fgm_model.attack()
        out_attack, _ = gnn_model(batch_train_data)
        out_attack = out_attack.view(-1)

        loss_adv = loss_fn(out_attack, batch_y)
        loss_adv.backward()
        fgm_model.restore()

        optimizer.step()

        train_num += batch_train_data.size(0)
        epoch_loss += loss.item() * batch_train_data.size(0)
        epoch_loss_adv += loss_adv.item() * batch_train_data.size(0)

    return epoch_loss / train_num, epoch_loss_adv / train_num


def predicting(test_loader, gnn_model, device):
    """更新预测函数以适应模型的新输出结构"""
    gnn_model.eval()  # 预测时确保使用 eval 模式
    total_preds = torch.Tensor()
    total_labels = torch.Tensor()

    with torch.no_grad():
        for test_idx, batch_test_data in enumerate(test_loader):
            batch_test_data = batch_test_data.to(device)
            # 预测时丢弃 embedding，只保留 out
            output, _ = gnn_model(batch_test_data)
            total_preds = torch.cat((total_preds, output.cpu()), 0)
            total_labels = torch.cat((total_labels, batch_test_data.y.view(-1, 1).cpu()), 0)

        total_labels_arr = total_labels.numpy().flatten()
        total_preds_arr = total_preds.numpy().flatten()

        # 根据预测分数动态获取核心基因 (这里阈值可以按需保留你设定的 0.6)
        threshold = 0.6
        core_genes = total_preds_arr > threshold
        core_gene_indices = np.where(core_genes)[0]

    metrics = get_metric(total_labels_arr, total_preds_arr)
    # 将 get_metric 返回的指标元组解包，并在最后加上 core_gene_indices
    return (*metrics, core_gene_indices)
if __name__ == "__main__":
    # get the hyperparameters
    config = get_config()
    n_splits = config.n_splits_topofallfeature
    train_batch_size = config.train_batch_size_topofallfeature
    test_batch_size = config.test_batch_size_topofallfeature
    cuda_name = config.cuda_name_topofallfeature
    drop_prob = config.drop_prob_topofallfeature
    n_output = config.n_output_topofallfeature
    lr = config.lr_topofallfeature
    num_epoches = config.num_epoches_topofallfeature
    weight_decay = config.weight_decay_topofallfeature
    kfold_root_path = config.kfold_root_path_topofallfeature
    ratio = config.ratio_topofallfeature
    raw_data_path = config.raw_data_path_topofallfeature
    modelling = config.modelling_topofallfeature
    model_saving_path = config.model_saving_path_topofallfeature
    core_gene_indices_list = []  # 用于存储每个 fold 的核心基因索引

    print('model:',modelling)
    #10-fold CV scheme
    test_auc = np.zeros(n_splits)
    test_aupr = np.zeros(n_splits)
    test_f1_score = np.zeros(n_splits)
    test_accuracy = np.zeros(n_splits)
    test_recall = np.zeros(n_splits)
    test_specificity = np.zeros(n_splits)
    test_precision = np.zeros(n_splits)

    for i in range(n_splits):
        print("This is fold:",i)
        print('-'*20)
        fold_path = os.path.join(kfold_root_path,'fold'+str(i))
        processed_data_file_train = os.path.join(fold_path,'processed','train.pt')
        processed_data_file_test = os.path.join(fold_path,'processed','test.pt')
        model_file_name = 'model_dict_for_fold_{}.pkl'.format(i)
        model_file_path = os.path.join(model_saving_path,model_file_name)
        if ((not os.path.isfile(processed_data_file_train)) or (not os.path.isfile(processed_data_file_test))):
            print('please run protein2graph.py to prepare data in pytorch format!')
        else:
            # train-validation-test scheme
            train_data_path = os.path.join(fold_path,'train_data.txt')
            test_data_path = os.path.join(fold_path,'test_data.txt')
            train_list = pd.read_csv(train_data_path,sep='\t',index_col=False)['Ensembl'].tolist()#GeneSymbol
            test_list = pd.read_csv(test_data_path,sep='\t',index_col=False)['Ensembl'].tolist()#GeneSymbol

            train_data = ProteinGraphDataset(root=fold_path,gene_list=train_list,mode="train",ratio=ratio,raw_data_path=raw_data_path)
            test_data = ProteinGraphDataset(root=fold_path,gene_list=test_list,mode="test",ratio=ratio,raw_data_path=raw_data_path)

            train_size = int(0.8 * len(train_data))
            valid_size = len(train_data) - train_size
            train_data, valid_data = torch.utils.data.random_split(train_data, [train_size, valid_size])

            train_loader = DataLoader(train_data, batch_size=train_batch_size, shuffle=True)  # the dataloader derived from torch geometric
            valid_loader = DataLoader(valid_data, batch_size=test_batch_size, shuffle=False)
            test_loader = DataLoader(test_data, batch_size=test_batch_size, shuffle=False)

            # adversarial training
            device = torch.device(cuda_name if torch.cuda.is_available() else "cpu")

            # adversarial attack
            if modelling == "gcn":
                gnn_model = GCNNet(esm_embeds=1538,drop_prob=drop_prob,n_output=n_output).to(device)
                fgm_model = FGM_GCN(gnn_model,bias_one="gcnconv1.bias",weight_one="gcnconv1.lin.weight",bias_two="gcnconv2.bias",weight_two="gcnconv2.lin.weight")

            elif modelling == "gat":
                gnn_model = GATNet(esm_embeds=1538,n_heads=2,drop_prob=drop_prob,n_output=n_output).to(device)
                fgm_model = FGM_GAT(gnn_model,bias_one="gcn1.bias",weight_one="gcn1.lin_src.weight",bias_two="gcn2.bias",weight_two="gcn2.lin_src.weight")

            elif modelling == "kangcn":
                gnn_model = kanGCNNet(esm_embeds=1538,drop_prob=drop_prob,n_output=n_output).to(device)
                fgm_model = FGM_KANGCN(gnn_model, bias_one="conv1.bias", weight_one="conv1.lin.weight",bias_two="conv2.bias", weight_two="conv2.lin.weight")


            elif modelling == "GNNs":
                gnn_model = GCNNet(esm_embeds=1538, drop_prob=drop_prob, n_output=n_output).to(device)
                fgm_model = FGM_GCN(gnn_model, bias_one="gcnconv1.bias", weight_one="gcnconv1.lin.weight",bias_two="gcnconv2.bias", weight_two="gcnconv2.lin.weight")

            elif modelling == "kangat":
                # gnn_model = GATNet(esm_embeds=1280, n_heads=2, drop_prob=drop_prob, n_output=n_output).to(device)
                # fgm_model = FGM_GAT(gnn_model, bias_one="gat_layer1.bias", weight_one="gat_layer1.lin_src.weight", bias_two="gat_layer2.bias", weight_two="gat_layer2.lin_src.weight")

                gnn_model = kanGATNet(esm_embeds=1538,n_heads=2,drop_prob=drop_prob,n_output=n_output).to(device)
                fgm_model = FGM_GAT(gnn_model,bias_one="gat_layer1.bias",weight_one="gat_layer1.lin_src.weight",bias_two="gat_layer2.bias",weight_two="gat_layer2.lin_src.weight")


            elif modelling == "chebykan":
                gnn_model = ChebykanGCNNet(esm_embeds=1538, drop_prob=drop_prob, n_output=n_output).to(device)
                fgm_model = FGM_KANGCN(gnn_model, bias_one="conv1.bias", weight_one="conv1.lin.weight", bias_two="conv2.bias", weight_two="conv2.lin.weight")

            # 2. 对于 FourierKAN
            elif modelling == "fourierkan":
                gnn_model = FourierkanGCNNet(esm_embeds=1538, drop_prob=drop_prob, n_output=n_output).to(device)
                fgm_model = FGM_KANGCN(gnn_model, bias_one="conv1.bias", weight_one="conv1.lin.weight", bias_two="conv2.bias", weight_two="conv2.lin.weight")

            # 3. 对于 JacobiKAN
            elif modelling == "jacobikan":
                gnn_model = JacobikanGCNNet(esm_embeds=1538, drop_prob=drop_prob, n_output=n_output).to(device)
                fgm_model = FGM_KANGCN(gnn_model, bias_one="conv1.bias", weight_one="conv1.lin.weight",bias_two="conv2.bias", weight_two="conv2.lin.weight")

            # 4. 对于 KAN
            elif modelling == "kan":
                gnn_model = KanGCNNet(esm_embeds=1538, drop_prob=drop_prob, n_output=n_output).to(device)
                fgm_model = FGM_KANGCN(gnn_model, bias_one="conv1.bias", weight_one="conv1.lin.weight", bias_two="conv2.bias",weight_two="conv2.lin.weight")

            # 5. 对于 TaylorKAN
            elif modelling == "taylorkan":
                gnn_model = TaylorkanGCNNet(esm_embeds=1538, drop_prob=drop_prob, n_output=n_output).to(device)
                fgm_model = FGM_KANGCN(gnn_model, bias_one="conv1.bias", weight_one="conv1.lin.weight", bias_two="conv2.bias", weight_two="conv2.lin.weight")

            # 6. 对于 WaveletKAN
            elif modelling == "waveletkan":
                gnn_model = kanWaveletGCNNet(esm_embeds=1538, drop_prob=drop_prob, n_output=n_output).to(device)
                fgm_model = FGM_KANGCN(gnn_model, bias_one="conv1.bias", weight_one="conv1.lin.weight", bias_two="conv2.bias", weight_two="conv2.lin.weight")



            elif modelling == "ChebykanGCNNet":
                gnn_model = kanGCNNet(esm_embeds=1538,drop_prob=drop_prob,n_output=n_output).to(device)
                fgm_model = FGM_KANGCN(gnn_model, bias_one="conv1.bias", weight_one="conv1.lin.weight",bias_two="conv2.bias", weight_two="conv2.lin.weight")


            else:
                gnn_model = SAGENet(esm_embeds=1538, drop_prob=drop_prob, n_output=n_output).to(device)
                fgm_model = FGM_SAGE(gnn_model, bias_one="gcnconv1.lin_l.bias", weight_one="gcnconv1.lin_l.weight", bias_two="gcnconv2.lin_l.bias", weight_two="gcnconv2.lin_r.weight")

            optimizer = torch.optim.Adam(gnn_model.parameters(), lr=lr, weight_decay=weight_decay)
            # 定义学习率衰减器
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)
            # 删掉这行：loss_fn = FocalLoss(alpha=0.8, gamma=2.0).to(device)

            # 替换为带轻微正样本权重的 BCE（让模型稍微偏心一点核心基因，但不至于破坏 Precision）
            pos_weight = torch.tensor([2.0]).to(device)
            loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

            best_val_aupr = 0.0

            for epoch in range(num_epoches):
                print('Epoch{}/{}'.format(epoch, (num_epoches - 1)))
                print('*' * 10)

                #### adversarial training procedure
                epoch_loss, epoch_loss_adv = adversarial_training(gnn_model, train_loader, device, optimizer, loss_fn,
                                                                  fgm_model)
                print("epoch_loss:", epoch_loss)
                print("epoch_loss_adv:", epoch_loss_adv)

                #### validating the model
                val_TP, val_FP, val_FN, val_TN, val_fpr, val_tpr, val_auc, val_aupr, val_f1_score, val_accuracy, val_recall, val_specificity, val_precision, core_gene_indices = predicting(
                    valid_loader, gnn_model, device)

                # 👉 【关键修改位置】：获取到 val_aupr 后，立刻更新学习率
                scheduler.step(val_aupr)

                # taking the aupr as golden standard, save the model parameter for loading in test
                if val_aupr > best_val_aupr:
                    print("val_auc:", val_auc)
                    print('val_aupr:', val_aupr)
                    print("val_f1_score", val_f1_score)
                    print("val_accuracy", val_accuracy)
                    print("val_recall", val_recall)
                    print("val_specificity", val_specificity)
                    print("val_precision", val_precision)

                    # save the model parameter for loading in test
                    torch.save(gnn_model, model_file_path)
                    best_val_aupr = val_aupr

            #### test procedure (这一块应该与 for epoch 循环平级，属于当前折 fold 的最后一步)
            checkpoint = torch.load(model_file_path, weights_only=False)
            TP, FP, FN, TN, fpr, tpr, auc, aupr, f1_score, accuracy, recall, specificity, precision, core_gene_indices = predicting(
                test_loader, checkpoint, device)

            test_auc[i] = auc
            test_aupr[i] = aupr
            test_f1_score[i] = f1_score
            test_accuracy[i] = accuracy
            test_recall[i] = recall
            test_specificity[i] = specificity
            test_precision[i] = precision

            # Store core gene indices for this fold
            core_gene_indices_list.append(core_gene_indices)

            print('test_auc:', auc)
            print('test_aupr:', aupr)
            print('f1_score:', f1_score)
            print('accuracy:', accuracy)
            print('recall:', recall)
            print('specificity:', specificity)
            print('precision:', precision)

            # 加载基因列表 (⚠️ 友情提示：请确认这里你的用户名路径是 ubuntu/wzy 还是 wuzuyao，之前的日志里你是在 /datanew/wuzuyao/ 下运行的)
            gene_list_path = os.path.join(
                '/datanew/wuzuyao/Bingo/data/human/kfold_splitted_data/fold' + str(i) + '/test_data.txt')
            gene_list = pd.read_csv(gene_list_path, sep='\t', index_col=False)['Ensembl'].tolist()

            # 在主程序的最后部分，替换输出核心基因索引的代码：
            core_genes_output = [gene_list[idx] for idx in core_gene_indices]

            # 输出基因名称
            print("Total core genes: {}".format(len(core_genes_output)))
            print("Ensembl")
            for gene in core_genes_output:
                print(gene)

            # Print core gene indices
            print("Core gene indices:", core_gene_indices)

        # ==============================================================================
        # 以下代码应该在 K折交叉验证 (for i in range(folds):) 整个大循环的外面！
        # ==============================================================================
        print("All core gene indices across folds:", core_gene_indices_list)

        mean_auroc = np.mean(test_auc)
        mean_aupr = np.mean(test_aupr)
        mean_f1 = np.mean(test_f1_score)
        mean_acc = np.mean(test_accuracy)
        mean_recall = np.mean(test_recall)
        mean_specificity = np.mean(test_specificity)
        mean_precision = np.mean(test_precision)

        print('mean_auroc:', mean_auroc)
        print('mean_aupr:', mean_aupr)
        print('mean_f1:', mean_f1)
        print('mean_acc:', mean_acc)
        print('mean_recall:', mean_recall)
        print('mean_specificity:', mean_specificity)
        print('mean_precision:', mean_precision)

        std_auc = np.std(test_auc)
        std_aupr = np.std(test_aupr)
        std_f1 = np.std(test_f1_score)
        std_acc = np.std(test_accuracy)
        std_recall = np.std(test_recall)
        std_specificity = np.std(test_specificity)
        std_precision = np.std(test_precision)

        print('std_auc:', std_auc)
        print('std_aupr:', std_aupr)
        print('std_f1:', std_f1)
        print('std_acc:', std_acc)
        print('std_recall:', std_recall)
        print('std_specificity:', std_specificity)
        print('std_precision:', std_precision)