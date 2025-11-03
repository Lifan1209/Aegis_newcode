import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
from sklearn.manifold import TSNE
import torch
import torch.nn as nn
from models import FlowEmbedder,StructEmbedder,Classifier
from sklearn.metrics import silhouette_score
import pickle
import tqdm

class Host:
    def __init__(self, ip, flows, time_diff, flow_indices,p=0.9):
        self.ip = ip
        self.time_diff = time_diff# 该host关联的流的创建时间列表
        self.flow_indices = flow_indices # 该host关联的流的索引
        self.flows = flows
        if len(time_diff) > 1:
            self.lambda_est = 1 / np.mean(time_diff[1:])
        else:
            self.lambda_est = 0
        self.thresh = -np.log(1 - p) / self.lambda_est
        self.burst_on = False

        self.next_flow_ptr = 0 # 指向下一条待训练流的指针

    def update_dist(self, p=0.9):
        self.lambda_est = 1 / np.mean(self.time_diff[1:])
        self.thresh = -np.log(1 - p) / self.lambda_est
        


val_features = ['packet_ct','sum_bytes','duration','avg_interval','min_interval','max_interval','avg_packet_len','min_packet_len','max_packet_len']
struct_features = ['src_ip','dst_ip','src_port','dst_port','protocol','first_ts','last_ts']
seen_ip_list = []


def process_train_data(train_data,ds_name): # 传参的是引用
    # 划分训练集和测试集
    # 对训练集增加burst列
    # 对训练集按src_ip分组，组内按时间排序（对每个ip存储关联流的idx，以及一个指针指向下一条待训练流）
    # 统计每个src_ip的流创建时间间隔，连续时间间隔小于thresh且标签相同的流为一个burst，burst列赋一个自增值，否则burst列为-1
    if train_data is None:
        with open(f'SeenIPs_{ds_name}.pkl', 'rb') as f:
            SeenIPs = pickle.load(f)
        train_data = pd.read_csv(f'{ds_name}_with_burst.csv')

        return SeenIPs,train_data
    
    train_data['burst'] = -1
    burst_id = 0 # 表示正在处理的burst编号
    grouped = train_data.groupby('src_ip') # 组内按时间排序（吗？）

    SeenIPs = {}
    # for src_ip, group in grouped:
    for src_ip, group in tqdm.tqdm(grouped, desc="Processing training data"):
        seen_ip_list.append(src_ip)
        # group = group.sort_values(by='first_ts').reset_index()
        time_diff = group['first_ts'].diff().fillna(0).values
        group_indices = group.index.tolist()
        src = Host(src_ip, group, time_diff, group_indices, p=0.9)
        SeenIPs[src_ip] = src

        # print(f"Processing src_ip: {src_ip}, number of flows: {len(group)}")
        # print("time_diffs:", src.time_diff)
        # print(f"src: lambda_est={src.lambda_est}, thresh={src.thresh}")

        for i in range(1, len(group)):
            cur_flow = group.iloc[i]
            last_flow = group.iloc[i-1]
            cur_idx = group_indices[i]
            last_idx = group_indices[i-1]

            if src.time_diff[i] <= src.thresh and cur_flow['label'] == last_flow['label']:
                if not src.burst_on:
                    src.burst_on = True
                    burst_id += 1
                    # 打印cur_flow在train_data中的index
                    
                    train_data.at[cur_idx, 'burst'] = burst_id
                    train_data.at[last_idx, 'burst'] = burst_id
                else:
                    train_data.at[cur_idx, 'burst'] = burst_id
                
            else:
                src.burst_on = False
    
    # 保存SeenIPs到文件
    with open(f'SeenIPs_{ds_name}.pkl', 'wb') as f:
        pickle.dump(SeenIPs, f)
    with open(f'{ds_name}_with_burst.csv', 'w') as f:
        train_data.to_csv(f, index=False)


    return SeenIPs,train_data


    
def train(SeenIPs, device='cpu'):
    # 每次随机选择batch_size个ip的下一条待训练流，组成一个batch
    # 对于训练集中每条流X，用GAT求它的nb_emb（只能用比它早的流），并保存，然后求它对于y的损失，作为loss1；
    # 若burst!=-1, 则再求它的nb_emb与同burst中比它早的其他流的nb_emb的平均距离，作为loss2；总损失为loss1+alpha*loss2
    flow_dim = 32
    structure_dim = 32
    flow_embedder = FlowEmbedder(input_dim = len(val_features), embed_dim = 256, num_heads = 4, output_dim=flow_dim, dropout=0.1, batch_first=True)
    struct_embedder = StructEmbedder(input_dim = len(struct_features),output_dim=structure_dim)
    classifier = Classifier(input_dim=flow_dim+structure_dim, hidden_dim=64, output_dim=1)
    flow_embedder.to(device)
    struct_embedder.to(device)
    classifier.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(list(flow_embedder.parameters()) + list(struct_embedder.parameters()) + list(classifier.parameters()), lr=0.001)


    for epoch in range(50):
        # 逐个处理每个ip（后续可以用batch+mask加速）
        for ip, host in SeenIPs.items():
            # 计算flows的self-attention
            flow_features = host.flows[val_features].values
            flow_features = torch.tensor(flow_features, dtype=torch.float, device=device)
            flow_emb = flow_embedder(flow_features.unsqueeze(0))  # return: (num_flows, flow_dim),tensor

            structure_features = host.flows[struct_features]
            structure_emb = struct_embedder(structure_features) # return: (num_flows, structure_dim),tensor

            labels = torch.tensor(host.flows['label'].values, dtype=torch.float, device=device).unsqueeze(1)

            combined_emb = torch.cat([flow_emb, structure_emb], dim=1)
            outputs = classifier(combined_emb)

            loss1 = criterion(outputs, labels)

            # 第二项损失是silhouette coefficient(轮廓系数)的负值
            # 把burst=-1的流去掉
            burst_indices = host.flows[host.flows['burst'] != -1].index.tolist()
            if len(burst_indices) > 1:
                burst_flow_emb = flow_emb[burst_indices].cpu().detach().numpy()
                burst_labels = host.flows.loc[burst_indices, 'burst'].values
                sil_score = silhouette_score(burst_flow_emb, burst_labels)
                loss2 = -sil_score
            else:
                loss2 = 0.0

            total_loss = loss1 + 0.1 * loss2
            # 反向传播和优化
            total_loss.backward()
            optimizer.step()
            print(f"Epoch [{epoch+1}/10], IP: {ip}, Loss1: {loss1.item():.4f}, Loss2: {loss2:.4f}, Total Loss: {total_loss.item():.4f}")
            optimizer.zero_grad()



if __name__ == "__main__":
    filename = 'flows/ackport_ipv4_flow_data.csv'
    # 识别cuda
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    data = pd.read_csv(filename)
    data = data.dropna()
    data = data.sort_values(by='first_ts').reset_index(drop=True)
    # 划分训练集和测试集
    train_size = int(0.8 * len(data))
    train_data = data.iloc[:train_size].copy()
    test_data = data.iloc[train_size:].copy()

    # 处理训练集，增加burst列
    SeenIPs,train_data = process_train_data(None, 'ackport')
    print(train_data['burst'].value_counts())
    # 训练模型
    train(SeenIPs, device=device)
    