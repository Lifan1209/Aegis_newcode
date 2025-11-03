# 使用简单全连接神经网络分类

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import os

val_features = ['packet_ct','sum_bytes','duration','avg_interval','min_interval','max_interval','avg_packet_len','min_packet_len','max_packet_len']
struct_features = ['src_ip','dst_ip','src_port','dst_port','protocol','first_ts','last_ts']


class Toy(nn.Module):
    def __init__(self, input_dim,  output_dim):
        super().__init__()
        self.fc1 = torch.nn.Linear(input_dim, input_dim//3*2)
        self.fc2 = torch.nn.Linear(input_dim//3*2, output_dim)
        self.act = torch.nn.ReLU()

        torch.nn.init.xavier_normal_(self.fc1.weight)
        torch.nn.init.xavier_normal_(self.fc2.weight)

    def forward(self, x):
        x = self.act(self.fc1(x))
        x = self.fc2(x)
        x = F.softmax(x, dim=1)  # 使用softmax激活函数
        return x
    
def train_toy_model(model, X, y,X_test,y_test, epochs=100, batch_size=256, learning_rate=0.01, device='cpu'):
    # Convert data to PyTorch tensors
    X_tensor = torch.tensor(X, dtype=torch.float32, device=device)
    # 把y转换成0-1
    y = np.array(y, dtype=int)  # 确保y是整数类型
    # 把y转换成one-hot编码
    onehot_y = np.zeros((y.size, output_dim))
    for i in range(y.size):
        onehot_y[i, y[i]] = 1
    # print(onehot_y[:10])  # 打印前10个one-hot编码
    y_tensor = torch.tensor(onehot_y, dtype=torch.float32, device=device)  # 使用long类型的tensor作为标签
    print(f"X_tensor shape: {X_tensor.shape}, y_tensor shape: {y_tensor.shape}")


    # Create DataLoader
    dataset = TensorDataset(X_tensor, y_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.to(device)
    # Initialize model, loss function and optimizer
    criterion = nn.BCEWithLogitsLoss() if output_dim > 1 else nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop
    for epoch in range(epochs):
        model.train()
        for batch_X, batch_y in dataloader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

        # if (epoch + 1) % 10 == 0:
        # print(f'Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.4f}')
        acc,recall = evaluate_toy_model(model, X_test, y_test, device=device)
        if acc>0.98 and recall>0.98:
            print(f'[Early stop at epoch [{epoch + 1}]] Loss: {loss.item():.4f}, Accuracy: {acc:.4f}, Recall: {recall:.4f}')
            break

    return model

def evaluate_toy_model(model, X_test, y_test, device='cpu'):
    model.to(device)
    model.eval()
    with torch.no_grad():
        X_tensor = torch.tensor(X_test, dtype=torch.float32, device=device)
        y_tensor = torch.tensor(y_test, dtype=torch.float32, device=device)  # 使用float类型的tensor作为标签
        outputs = model(X_tensor)  # 将输出移到CPU上以便处理
        _, predicted = torch.max(outputs.data, 1)
        accuracy = (predicted == y_tensor).sum().item() / len(y_test)
        recall = (predicted[y_tensor==1]==1).sum().item() / (y_tensor==1).sum().item()

    # print(f'Accuracy: {accuracy:.4f}')
    return accuracy,recall

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    difficulty = 'hard'  # 'easy' or 'hard'
    base_path = 'flows'
    with open(f'{base_path}/{difficulty}_datasets.txt', 'r') as f:
        files = f.read().splitlines()
    # files = ['ackport_ipv4_flow_data.csv']

    result_file = f'toy_results_{difficulty}.csv'
    if os.path.exists(result_file):
        finished_record = pd.read_csv(result_file)
        finished_files = finished_record['Dataset'].values
    else:
        finished_files = []
    # files = ['lrtcpdos05_ipv4_flow_data.csv','lrtcpdos10_ipv4_flow_data.csv']

    records=[]
    i=0
    for file_name in files:
        if file_name.endswith('.csv'):
            print(f"Processing file: {file_name}")
            # 读取数据
            data = pd.read_csv(os.path.join(base_path, file_name), low_memory=True, sep=',')
            data = data.dropna().reset_index(drop=True)

            attack_idx = data.index[data['label']==1].tolist()
            first_attack_idx = attack_idx[0]
            last_attack_idx = attack_idx[-1]
            data = data[max(first_attack_idx-200,0):min(last_attack_idx+200,len(data))].reset_index(drop=True)
            print(f"Data shape after trimming: {data.shape}")

            malicious_count = data['label'].sum()
            print(f"Malicious count: {malicious_count}, Benign count: {data.shape[0]-malicious_count}")

            # normalization
            # 去掉first_ts和last_ts列
            X = data[val_features].values
            y = data['label'].values
            input_dim = X.shape[1]
            output_dim = len(np.unique(y))

            # 每列归一化
            X = (X - X.mean(axis=0)) / X.std(axis=0)

            # 划分训练集和测试集
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
            model = Toy(input_dim, output_dim)

            acc_before, recall_before =evaluate_toy_model(model, X_test, y_test, device=device)

            # 训练模型
            model = train_toy_model(model, X_train, y_train, X_test,y_test, epochs=10, batch_size=256, learning_rate=0.001, device=device)
            # 测试模型
            acc_after, recall_after = evaluate_toy_model(model, X_test, y_test, device=device)
            print(f"Accuracy before training: {acc_before:.4f}, Accuracy after training: {acc_after:.4f}")
            print(f"Recall before training: {recall_before:.4f}, Recall after training: {recall_after:.4f}")

            records.append([file_name.replace('_flow_data.csv', ''),data.shape[0]-malicious_count,malicious_count, acc_before,recall_before, acc_after,  recall_after])
            i+=1
            
            print()
            # if (i+1) % 10 == 0:
    df = pd.DataFrame(records, columns=['Dataset','benign_ct','malicious_ct', 'acc(before)','recall(before)', 'acc(after)',  'recall(after)'])
    df.to_csv(result_file, index=False)

            # break

