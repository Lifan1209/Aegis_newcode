import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import os
from sklearn.model_selection import train_test_split
import tqdm
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

class Hahaha(nn.Module):
    def __init__(self, input_dim, hidden_dim, class_num):
        super().__init__()


    def forward(self, target, neighbours):


def resample(X, neighbours, y, min_att_rate=-1):
    if min_att_rate < 0:
        return X, neighbours, y
    
    # 计算y中1的数量
    att_idx = torch.where(y[:, 1] == 1)[0]
    ben_idx = torch.where(y[:, 0] == 1)[0]
    
    # 计算攻击样本的比例
    att_ratio = len(att_idx) / (len(ben_idx) + len(att_idx))
    if att_ratio >= min_att_rate:
        return X, neighbours, y
    
    # 计算需要采样的良性样本数量
    exp_ben_ct = int(len(att_idx) / min_att_rate - len(att_idx))
    
    # 从ben_idx中随机选择exp_ben_ct个索引
    chosen_ben_idx = ben_idx[torch.randint(len(ben_idx), (exp_ben_ct,))]
    
    # 合并索引并排序
    new_idx = torch.cat((att_idx, chosen_ben_idx))
    new_idx = torch.sort(new_idx)[0]
    
    # 使用新索引选择数据
    return X[new_idx], neighbours[new_idx], y[new_idx]


class Trainer:
    def __init__(self, X, neighbours, y, test_ratio=0.2, epochs=50, batch_size=256, sector_size=2048, learning_rate=0.01, device='cpu',criterion=None, optimizer=None):
        self.X = torch.tensor(X, dtype=torch.float32, device=device)
        # Convert neighbours to PyTorch tensors
        self.neighbours = torch.tensor(neighbours, dtype=torch.float32, device=device)
        # 把y转换成0-1
        y = np.array(y, dtype=int)  # 确保y是整数类型
        # 把y转换成one-hot编码
        onehot_y = np.zeros((y.size, 2))
        for i in range(y.size):
            onehot_y[i, y[i]] = 1
        # print(onehot_y[:10])  # 打印前10个one-hot编码
        self.y = torch.tensor(onehot_y, dtype=torch.float32, device=device)  # 使用long类型的tensor作为标签
        # print(f"X_tensor shape: {X_tensor.shape}, y_tensor shape: {y_tensor.shape}")

        # 看看y中有多少个1
        print(f"Total samples: {len(y)}, Malicious samples: {torch.sum(self.y[:,1])}, Benign samples: {torch.sum(self.y[:,0])}")

        self.epochs = epochs
        self.batch_size = batch_size
        self.sector_size = sector_size
        self.learning_rate = learning_rate
        self.device = device
        
        if criterion is None:
            self.criterion = nn.BCEWithLogitsLoss()
        else:
            self.criterion = criterion
        if optimizer is None:
            self.optimizer = optim.Adam
        else:
            self.optimizer = optimizer

        # # 划分训练集和测试集
        # X_train, X_test, neighbours_train, neighbours_test, y_train, y_test = train_test_split(
        #     X, neighbours, Y, test_size=0.2, random_state=42
        # )
        self.train_size = int(len(self.X) * (1 - test_ratio))
        self.X_train = self.X[:self.train_size]
        self.neighbours_train = self.neighbours[:self.train_size]
        self.y_train = self.y[:self.train_size]
        self.X_test = self.X[self.train_size:]
        self.neighbours_test = self.neighbours[self.train_size:]
        self.y_test = self.y[self.train_size:]

        self.X_train, self.neighbours_train, self.y_train = resample(self.X_train, self.neighbours_train, self.y_train, att_rate =-1)



        print(f"Training set shape: {self.X_train.shape}, Test set shape: {self.X_test.shape}")
        print(f"Neighbours training set shape: {self.neighbours_train.shape}, Neighbours test set shape: {self.neighbours_test.shape}")
        # 打印训练集和测试集中恶意流量
        print(f"Training set malicious count: {torch.sum(self.y_train[:,1])}/{len(self.y_train)}")
        print(f"Test set malicious count: {torch.sum(self.y_test[:,1])}/{len(self.y_test)}")

        # 去掉训练集中的恶意流量
        # X_train = X_train[y_train == 0]
        # neighbours_train = neighbours_train[y_train == 0]
        # y_train = y_train[y_train == 0]

        # dataloader
        

        self.gat_model = invariantGAT(input_dim=X.shape[1], hidden_dim=64, class_num=2).to(device)
        # self.disentangler = CausalDisentangler(input_dim=X.shape[1], hidden_dim=32, class_num=2).to(device)
    def evaluate(self):
        self.gat_model.eval()
        with torch.no_grad():
            causal_res, sc_res = self.gat_model(self.X_test, self.neighbours_test)
            _, predicted = torch.max(causal_res, 1)
            _, predicted_sc = torch.max(sc_res, 1)
            y_true = torch.argmax(self.y_test, dim=1)

            correct = (predicted == y_true).sum().item()
            accuracy = correct / len(y_true)

            correct_sc = (predicted_sc == y_true).sum().item()
            accuracy_sc = correct_sc / len(y_true)

        return accuracy, accuracy_sc
    
    def final_evluate(self):
        self.gat_model.eval()
        with torch.no_grad():
            causal_res, sc_res = self.gat_model(self.X_test, self.neighbours_test)
            _, predicted = torch.max(causal_res, 1)
            y_true = torch.argmax(self.y_test, dim=1)

            correct = (predicted == y_true).sum().item()
        accuracy = correct / len(y_true)

        # 计算混淆矩阵
        cm = confusion_matrix(y_true.cpu().numpy(), predicted.cpu().numpy())
        print(f'Confusion Matrix:\n{cm}')
        fpr = cm[0, 1] / (cm[0, 1] + cm[0, 0]) if (cm[0, 1] + cm[0, 0]) > 0 else 0
        
        recall = cm[1, 1] / (cm[1, 1] + cm[1, 0]) if (cm[1, 1] + cm[1, 0]) > 0 else 0
        precision = cm[1, 1] / (cm[1, 1] + cm[0, 1]) if (cm[1, 1] + cm[0, 1]) > 0 else 0

        F1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        res = {
            'bn_ct': int(torch.sum(self.y_test[:,0])),
            'mal_ct': int(torch.sum(self.y_test[:,1])),
            'acc': accuracy,
            'fpr': fpr,
            'recall': recall,
            'precision': precision,
            'F1': F1,
            # 'confusion_matrix': cm
        }

        return res


    def train(self):
        gat_optimizer = self.optimizer(self.gat_model.parameters(), lr=self.learning_rate)
        # Training loop
        hit = 0
        last_loss = -1
        keep_times = 0
        for epoch in range(self.epochs):
            self.gat_model.train()
            # Create DataLoader
            dataset = TensorDataset(self.X_train, self.neighbours_train, self.y_train)
            dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

            for batch_X, batch_neighbours, batch_y in dataloader:
                gat_optimizer.zero_grad()
                res, _ = self.gat_model(batch_X, batch_neighbours)
                loss = self.criterion(res, batch_y)
                loss.backward()
                gat_optimizer.step()
            
            acc = self.evaluate()
            # if acc > 0.99:
            #     hit += 1
            # else:
            #     hit = 0
            # if hit >= 3:
            #     print("Early stopping as accuracy > 99%")
            #     break

            if abs(loss.item() - last_loss)<0.001:
                keep_times += 1
            else:
                keep_times = 0
            last_loss = loss.item()
            if keep_times >=5:
                print("Early stopping as accuracy does not improve")
                break

            if (epoch + 1) % 1 == 0:
                print(f'Epoch [{epoch + 1}/{self.epochs}], Loss: {loss.item():.4f}')
                # 评估正确率
                print(f'Accuracy: {acc:.4f}')

                
        # 返回模型
        return self.gat_model

    def evaluate(self):
        self.gat_model.eval()
        with torch.no_grad():
            res, _ = self.gat_model(self.X_test, self.neighbours_test)
            _, predicted = torch.max(res, 1)
            y_true = torch.argmax(self.y_test, dim=1)

            correct = (predicted == y_true).sum().item()
            accuracy = correct / len(y_true)

        return accuracy
    
    def final_evluate(self):
        self.gat_model.eval()
        with torch.no_grad():
            res, _ = self.gat_model(self.X_test, self.neighbours_test)
            _, predicted = torch.max(res, 1)
            y_true = torch.argmax(self.y_test, dim=1)

            correct = (predicted == y_true).sum().item()
        accuracy = correct / len(y_true)

        # 计算混淆矩阵
        cm = confusion_matrix(y_true.cpu().numpy(), predicted.cpu().numpy())
        print(f'Confusion Matrix:\n{cm}')
        fpr = cm[0, 1] / (cm[0, 1] + cm[0, 0]) if (cm[0, 1] + cm[0, 0]) > 0 else 0
        
        recall = cm[1, 1] / (cm[1, 1] + cm[1, 0]) if (cm[1, 1] + cm[1, 0]) > 0 else 0
        precision = cm[1, 1] / (cm[1, 1] + cm[0, 1]) if (cm[1, 1] + cm[0, 1]) > 0 else 0

        F1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        res = {
            'bn_ct': int(torch.sum(self.y_test[:,0])),
            'mal_ct': int(torch.sum(self.y_test[:,1])),
            'acc': accuracy,
            'fpr': fpr,
            'recall': recall,
            'precision': precision,
            'F1': F1,
            # 'confusion_matrix': cm
        }

        return res

    def test_batchly(self, test_batch_size=2048):
        self.gat_model.eval()
        dataset = TensorDataset(self.X_test, self.neighbours_test, self.y_test)
        dataloader = DataLoader(dataset, batch_size=test_batch_size, shuffle=False)
        pos_rates = []
        fprs = []
        recalls = []
        precisions = []
        F1s = []
        accs = []

        with torch.no_grad():
            for batch_X, batch_neighbours, batch_y in dataloader:
                res, _ = self.gat_model(batch_X, batch_neighbours)
                preds = torch.sigmoid(res).cpu().numpy()
                y_true = batch_y.cpu().numpy()
                # 如果没有正样本，则与正样本有关的指标都设为0
                mal_ct = np.sum(y_true[:,1])

                if mal_ct == 0:
                    pos_rates.append(0)
                    fprs.append(-1)
                    recalls.append(-1)
                    precisions.append(-1)
                    F1s.append(-1)
                    accs.append(np.sum(np.argmax(y_true, axis=1) == np.argmax(preds, axis=1)) / len(y_true))
                    continue
                # 计算混淆矩阵
                cm = confusion_matrix(np.argmax(y_true, axis=1), np.argmax(preds, axis=1))
                # print(f'Confusion Matrix:\n{cm}')
                fpr = cm[0, 1] / (cm[0, 1] + cm[0, 0]) if (cm[0, 1] + cm[0, 0]) > 0 else 0
                recall = cm[1, 1] / (cm[1, 1] + cm[1, 0]) if (cm[1, 1] + cm[1, 0]) > 0 else 0
                precision = cm[1, 1] / (cm[1, 1] + cm[0, 1]) if (cm[1, 1] + cm[0, 1]) > 0 else 0
                F1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                acc = (cm[0,0]+cm[1,1])/np.sum(cm)
                print(f'Mal-flow count: {mal_ct}/{len(y_true)}, Batch Accuracy: {acc}, FPR: {fpr}, Recall: {recall}, Precision: {precision}, F1: {F1}')
                fprs.append(fpr)
                recalls.append(recall)
                precisions.append(precision)
                F1s.append(F1)
                accs.append(acc)
                pos_rates.append(mal_ct / len(y_true))

        return pos_rates, fprs, recalls, precisions, F1s, accs
            
                
                


def preprocess_hv(base_path, file_name, num_neighbours=30):
    # 读取数据
    data = pd.read_csv(os.path.join(base_path, file_name), low_memory=True, sep=',')

    # fake_mid_point = int(len(data) *0.8)
    # data = data.iloc[max(fake_mid_point-10000,0):min(fake_mid_point+10000,len(data))]  # 只取中间的20000行数据
    
    # 计算恶意流量数量
    malicious_count = data[data['label'] == 1].shape[0]
    print(f"Malicious flows count: {malicious_count}")
    if malicious_count < 100:
        print(f"Skipping {file_name} due to insufficient malicious flows.")
        return None, None, None

    # 对除了label, first_ts, last_ts之外的所有列进行归一化
    label, first_ts, last_ts = data['label'], data['first_ts'], data['last_ts']
    data = data.drop(columns=['label', 'first_ts', 'last_ts'])
    # normalization
    data = (data - data.mean()) / data.std()
    # 恢复label, first_ts, last_ts
    data['label'] = label
    data['first_ts'] = first_ts

    # 为每个x找到邻居
    # 按src_ip分组
    # malicious_count = data[data['label'] == 1].shape[0]
    # benign_count = len(label) - malicious_count


    # if(malicious_count<benign_count):
    #     # 如果恶意流量少于正常流量，选择正常流量的3倍
    #     select_rate = min(benign_count*3 / malicious_count,1)
    #     less = 1
    # else:
    #     # 如果恶意流量多于正常流量，选择恶意流量的3倍
    #     select_rate = min(malicious_count*3 / benign_count,1)
    #     less = 0
    
    # if min(benign_count, malicious_count) > 10000:
    #     less = -1
    #     select_rate = 40000/len(data)


    if not os.path.exists(os.path.join(base_path, f'neighbours/nb_{num_neighbours}_{file_name[:-14]}.npy')):
        grouped = data.groupby('src_ip')
        X = []
        neighbours = []
        Y = []

        total_group = len(grouped)
        
        # for src_ip, group in grouped:
        for src_ip, group in tqdm.tqdm(grouped, total=total_group, desc=f"Processing {file_name}"):
            # 排序
            group = group.sort_values(by='first_ts')
            for i in range(len(group)):
                if np.random.rand() > 0.5:
                    continue
                # if group.iloc[i]['label'] != less and np.random.rand() > select_rate:
                #     continue
                # 获取当前流的特征
                current_flow = group.iloc[i]
                # print(current_flow.dtypes)

                # 获取邻居流
                if i >=num_neighbours:
                    # 获取前一个流作为邻居
                    neighbour_flow = group.iloc[i-num_neighbours:i]
                else:
                    # 如果没有足够的邻居，就用前面的流，空余位置补0
                    neighbour_flow = group.iloc[:i]

                
                y = current_flow['label']

                current_features = current_flow.drop(labels=['label', 'first_ts' ]).apply(pd.to_numeric, errors='coerce').values
                
                neighbour_features = neighbour_flow.drop(columns=['label', 'first_ts']).apply(pd.to_numeric, errors='coerce').values


                neighbour_features_fixsize = np.zeros((num_neighbours, neighbour_features.shape[1]))
                neighbour_features_fixsize[:neighbour_features.shape[0], :] = neighbour_features

                X.append(current_features)
                neighbours.append(neighbour_features_fixsize)
                Y.append(y)
        # 将列表转换为numpy数组
        X = np.array(X)
        neighbours = np.array(neighbours)
        Y = np.array(Y)

        # 保存邻居
        np.save(os.path.join(base_path, f"neighbours/nb_{num_neighbours}_{file_name[:-14]}.npy"), neighbours)
        np.save(os.path.join(base_path, f"neighbours/X_{num_neighbours}_{file_name[:-14]}.npy"), X)
        np.save(os.path.join(base_path, f"neighbours/Y_{num_neighbours}_{file_name[:-14]}.npy"), Y)
    
    
    else:
        print(f"Loading precomputed neighbours for {file_name}...")
        neighbours = np.load(os.path.join(base_path, f'neighbours/nb_{num_neighbours}_{file_name[:-14]}.npy'))
        X = np.load(os.path.join(base_path, f'neighbours/X_{num_neighbours}_{file_name[:-14]}.npy'))
        Y = np.load(os.path.join(base_path, f'neighbours/Y_{num_neighbours}_{file_name[:-14]}.npy'))

    return X, neighbours, Y


def preprocess_cicids(base_path, file_name, num_neighbours=30):
    data = pd.read_csv(os.path.join(base_path, file_name), low_memory=True, sep=',')
    # 去掉columns中空白字符
    data.columns = [col.strip() for col in data.columns]
    print(data.columns)

    # 删掉有Nan的行
    data = data.dropna()
    
    # 筛选所有label为1的行
    # att_index = data[data['Label'] == 'BENIGN'].index
    # ben_index = data[data['Label'] != 'BENIGN'].index

    label, ts, src_ip, dst_ip = data['Label'], data['Timestamp'], data['Source IP'], data['Destination IP']
    data = data.drop(columns=['Label','Flow ID','Timestamp', 'Source IP','Destination IP'])
    # normalization
    data = (data - data.mean()) / data.std()
    # 恢复label, first_ts, last_ts
    data['label'] = label

    
    # 去掉label列

    # 将ip地址转换为数值
    data['Source IP'] = data['Source IP'].apply(lambda x: int.from_bytes(map(int, x.split('.')), 'big'))
    data['Destination IP'] = data['Destination IP'].apply(lambda x: int.from_bytes(map(int, x.split('.')), 'big'))

    print(data.shape)



if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    difficulty = 'hard'  # 'easy' or 'hard'

    base_path = 'flows'
    # files = os.listdir(base_path)
    # files = ['lrtcpdos05_ipv4_flow_data.csv','lrtcpdos10_ipv4_flow_data.csv']
    # with open('flows/hard_datasets.txt', 'r') as f:
    #     files = f.read().splitlines()
    with open(f'flows/{difficulty}_datasets.txt', 'r') as f:
        files = f.read().splitlines()

    record = []

    cross_acc = []


    for file_name in files:
        if file_name.endswith('_ipv4_flow_data.csv'):
            print(f"Processing file: {file_name}")
            # 读取数据
            X, neighbours, Y = preprocess_hv(base_path, file_name, num_neighbours=30)

            # 只保留第一次攻击和最后一次攻击之间的流量
            attack_idx = np.where(Y == 1)[0]
            first_attack_idx = attack_idx[0]
            last_attack_idx = attack_idx[-1]
            X = X[first_attack_idx:last_attack_idx+1]
            neighbours = neighbours[first_attack_idx:last_attack_idx+1]
            Y = Y[first_attack_idx:last_attack_idx+1]
            print(f"Data shape after trimming: {X.shape}, {neighbours.shape}, {Y.shape}")

            
            mal_ct = np.sum(Y == 1)

            # 让bn_ct=3*mal_ct
            if mal_ct == 0:
                print(f"Skipping {file_name} due to no malicious flows.")
                continue
            
            # bn_ct = 3 * mal_ct
            # bn_idxs = np.where(Y == 0)[0]
            # bn_idxs = np.random.choice(bn_idxs, size=bn_ct, replace=False)
            # # 只保留bn_idxs中的样本
            # sel_idxs = np.concatenate((np.where(Y == 1)[0], bn_idxs))
            # # 打乱顺序
            # np.random.shuffle(sel_idxs)
            
            # X = X[sel_idxs]
            # neighbours = neighbours[sel_idxs]
            # Y = Y[sel_idxs]

            # bn_ct = np.sum(Y == 0)
            # print(f'Total flows: {len(X)}, Malicious flows: {mal_ct}, Benign flows: {bn_ct}')



            # input_dim = X[0].shape[0]  # 特征维度
            # output_dim = 2

            # print(f"Input dimension: {input_dim}, Output dimension: {output_dim}")


            # trainer = Trainer(X, neighbours, Y, device=device, batch_size=64, epochs=50, learning_rate=0.001, test_ratio=0.2)
            trainer = Trainer(X, neighbours, Y, device=device, batch_size=64, epochs=20, learning_rate=0.001, test_ratio=0.7)
            model = trainer.train()

            # 保存模型
            torch.save(model.state_dict(), f'models/{difficulty}_{file_name.replace("_flow_data.csv", "")}.pth')

            # acc, acc_sc = trainer.evaluate()
            res = trainer.final_evluate()
            print(f"Final Evaluation on {file_name}: {res}")
            record.append([file_name.replace('_flow_data.csv', ''),res['bn_ct'],res['mal_ct'], res['acc'], res['fpr'], res['recall'], res['precision'], res['F1']])

            pos_rates, fprs, recalls, precisions, F1s, accs = trainer.test_batchly(test_batch_size=1024)
            # 画图
            plt.figure(figsize=(12, 8))
            plt.plot(pos_rates, 'o-', label='Positive Rate')
            plt.plot(fprs, 'x', label='FPR')
            plt.plot(recalls, '.', label='Recall')
            plt.plot(precisions,'*',  label='Precision')
            plt.plot(F1s,'x',  label='F1 Score')
            plt.plot(accs,'.--',  label='Accuracy')
            # y轴范围0-1
            plt.ylim(-0.1, 1.1)
            plt.xlabel('Batch')
            plt.ylabel('Metric Value')
            plt.title(f'Batch-wise Metrics for {file_name}')
            plt.legend()
            plt.tight_layout()
            
            plt.savefig(f'results/figures/GAT_smalltrainset_{difficulty}_{file_name.replace("_flow_data.csv", "")}_batch_metrics.png')
            plt.clf()

        # break 
        print()
        print()

    df = pd.DataFrame(record, columns=['dataset','benign_ct','malicious_ct','accuracy', 'FPR', 'recall', 'precision', 'F1'])
    print(df)
    df.to_csv(f'results/GAT_smalltrainset_{difficulty}_results.csv', index=False)
    print("Results saved.")


   
            


            




