import numpy as np
import pandas as pd
from Aegis_model import *
import os
import tqdm
import time
import pickle
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


val_features = ['packet_ct','sum_bytes','duration','avg_interval','min_interval','max_interval','avg_packet_len','min_packet_len','max_packet_len']
struct_features = ['src_ip','dst_ip','src_port','dst_port','protocol','first_ts','last_ts']

class Trainer:
    def __init__(self,ds_name, train_data, test_data, Asupernode_flow_idxs, Asupernode_emb, Bsupernode_flow_idxs, innode_idxs,emb_dim=64, device='cpu'):
        self.ds_name = ds_name
        self.train_data = train_data
        self.test_data = test_data
        self.Asupernode_flow_ids = Asupernode_flow_idxs
        self.Asupernode_emb = Asupernode_emb
        self.Bsupernode_flow_ids = Bsupernode_flow_idxs
        self.innode_idxs = innode_idxs
        self.emb_dim = emb_dim

        self.device = device

        self.innode_model = InnodeModel(input_dim=len(val_features),emb_dim=self.emb_dim, n_heads=1,dropout=0.1).to(self.device)
        self.B_model = NodeModel(input_dim=self.emb_dim, emb_dim=self.emb_dim, n_heads=1,dropout=0.1).to(self.device)
        self.C_model = NodeModel(input_dim=self.emb_dim, emb_dim=self.emb_dim, n_heads=1,dropout=0.1).to(self.device)
        self.D_model = NodeModel(input_dim=self.emb_dim, emb_dim=self.emb_dim, n_heads=1,dropout=0.1).to(self.device)

        self.classifier = Classifier(emb_dim=self.emb_dim, output_dim=1).to(self.device)

    def load_models(self, innode_path, B_path, C_path, D_path):
        try:
            self.innode_model.load_state_dict(torch.load(innode_path, map_location=self.device))
            self.B_model.load_state_dict(torch.load(B_path, map_location=self.device))
            self.C_model.load_state_dict(torch.load(C_path, map_location=self.device))
            self.D_model.load_state_dict(torch.load(D_path, map_location=self.device))
        except Exception as e:
            print(f"Error loading models: {e}")
            return
        print("Models loaded successfully.")


    def slowTrain(self, epochs=10,batch_size = 64, lr=0.001):
        optimizer = torch.optim.Adam(self.innode_model.parameters(), lr=lr)
        criterion = nn.BCEWithLogitsLoss() # 内部自动做sigmoid

        print("Starting slow training...")
        for epoch in range(epochs):
            self.innode_model.train()
            # bar
            with tqdm.tqdm(total=len(self.train_data)) as pbar:
                for start_idx in range(0, len(self.train_data), batch_size):
                    optimizer.zero_grad()
                    end_idx = min(start_idx + batch_size, len(self.train_data))
                    for flow_idx in range(start_idx, end_idx):
                        flow = train_data.iloc[flow_idx]

                        src_ip,dst_ip = flow['src_ip'], flow['dst_ip']
                        flow_innode_idx = self.innode_idxs[flow_idx]

                        # 处理Asupernode内部
                        nb_ids = self.Asupernode_flow_ids[src_ip][:flow_innode_idx] # 不包含当前flow
                        cur_flow_feat = flow[val_features].values.astype(np.float32)
                        cur_flow_feat = torch.tensor(cur_flow_feat, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(self.device)  # (1,1, F)
                        
                        A_nbs = self.train_data.iloc[nb_ids][val_features].values
                        A_nbs = torch.tensor(A_nbs, dtype=torch.float32).unsqueeze(0).to(self.device)  # (1, N, F)
                        innode_emb, new_snode_emb = self.innode_model(cur_flow_feat, A_nbs)  # (1,1, F), (1, N, F) (已经处理了空的情况)

                        
                        # print(f"flow idx {flow_idx}, innode_emb: {innode_emb}, new_snode_emb: {new_snode_emb}")
                        self.Asupernode_emb[src_ip] = new_snode_emb.squeeze(0).detach().cpu().numpy()

                        
                        # 处理与其他supernode的B度（可能为空）
                        # 和这条流同dst_ip的流的src_ip
                        B_nb_ids = self.Bsupernode_flow_ids[dst_ip]
                        if B_nb_ids is not None and len(B_nb_ids)>0:
                            B_snb_idxs = self.train_data.iloc[B_nb_ids]['src_ip'].unique().tolist()
                            B_snb_emb = self.Asupernode_emb[B_snb_idxs]
                            B_snb_emb = torch.tensor(B_snb_emb, dtype=torch.float32).unsqueeze(0).to(self.device)  # (1, M, D)
                            B_emb = self.B_model(new_snode_emb, B_snb_emb)  #(1,1,D),(1,N,D)-->(1,1,D)
                        else:
                            # print("B degree is empty.")
                            B_emb = new_snode_emb

                        # 处理与其他supernode的C度（可能为空）
                        C_nb_ids = self.Asupernode_flow_ids[dst_ip]
                        if C_nb_ids is not None and len(C_nb_ids)>0:
                            C_snb_idxs = self.train_data.iloc[C_nb_ids]['dst_ip'].unique().tolist()
                            C_snb_emb = self.Asupernode_emb[C_snb_idxs]
                            C_snb_emb = torch.tensor(C_snb_emb, dtype=torch.float32).unsqueeze(0).to(self.device)
                            C_emb = self.C_model(new_snode_emb, C_snb_emb)
                        else:
                            # print("C degree is empty.")
                            C_emb = new_snode_emb

                        # 处理与其他supernode的D度（可能为空）
                        D_nb_ids = self.Bsupernode_flow_ids[src_ip]
                        if D_nb_ids is not None and len(D_nb_ids)>0:
                            D_snb_idxs = self.train_data.iloc[D_nb_ids]['src_ip'].unique().tolist()
                            D_snb_emb = self.Asupernode_emb[D_snb_idxs]
                            D_snb_emb = torch.tensor(D_snb_emb, dtype=torch.float32).unsqueeze(0).to(self.device)
                            D_emb = self.D_model(new_snode_emb, D_snb_emb)
                        else:
                            # print("D degree is empty.")
                            D_emb = new_snode_emb

                        snode_wise_emb = torch.cat([B_emb, C_emb, D_emb], dim=-1)  # (1,1, 3D)
                        # print(f"snode_wise_emb: {snode_wise_emb}")
                        logits = self.classifier(innode_emb.squeeze(1), snode_wise_emb.squeeze(1))
                        label = torch.tensor([[flow['label']]], dtype=torch.float32).to(self.device)
                        loss = criterion(logits, label)
                        # print(f"flow idx {flow_idx}, logits: {logits.item():.4f}, label: {label.item()}, loss: {loss.item():.4f}")

                    loss.backward()
                    optimizer.step()
                    # update bar
                    pbar.update(end_idx - start_idx)
                    pbar.set_description(f"Epoch [{epoch+1}/{epochs}] Loss: {loss.item():.4f}")

            print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")
            # 保存模型
            torch.save(self.innode_model.state_dict(), f'{self.ds_name}_innode_model_epoch{epoch+1}.pth')
            torch.save(self.B_model.state_dict(), f'{self.ds_name}_B_model_epoch{epoch+1}.pth')
            torch.save(self.C_model.state_dict(), f'{self.ds_name}_C_model_epoch{epoch+1}.pth')
            torch.save(self.D_model.state_dict(), f'{self.ds_name}_D_model_epoch{epoch+1}.pth')
            torch.save(self.classifier.state_dict(), f'{self.ds_name}_classifier_epoch{epoch+1}.pth')

    def fastTrain(self, epochs = 10, batch_size=128, lr=0.001):
        optimizer = torch.optim.Adam(self.innode_model.parameters(), lr=lr)
        criterion = nn.BCEWithLogitsLoss()

        for epoch in range(epochs):
            self.innode_model.train()
            
            # 先逐个处理supernode
            flow_embs = np.zeros((len(self.train_data), self.emb_dim), dtype=np.float32)

            start_time = time.time()
            for src_ip in range(len(self.Asupernode_flow_ids)):
                nb_ids = self.Asupernode_flow_ids[src_ip]
                if nb_ids is None or len(nb_ids)==0:
                    # print(f"Supernode {src_ip} has no flows.")
                    continue
                group = self.train_data.iloc[nb_ids]
                flow_feats = group[val_features].values.astype(np.float32)
                flow_feats = torch.tensor(flow_feats, dtype=torch.float32).unsqueeze(0).to(self.device)
                innode_embs, snode_embs = self.innode_model(flow_feats, flow_feats)  # (1, N, F) self attention
                flow_embs[nb_ids] = innode_embs.squeeze(0).detach().cpu().numpy()
                self.Asupernode_emb[src_ip] = snode_embs.squeeze(0).detach().cpu().numpy()
            print(f"Supernode embedding computation took {time.time()-start_time:.2f} seconds.")

            # train_data放入trainloader
            dataset = TensorDataset(torch.tensor(flow_embs, dtype=torch.float32), 
                                    torch.tensor(self.train_data['src_ip'].values, dtype=torch.long),
                                    torch.tensor(self.train_data['dst_ip'].values, dtype=torch.long),
                                    torch.tensor(self.train_data['label'].values, dtype=torch.float32))
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)


            # 然后按batch训练
            with tqdm.tqdm(dataloader, desc=f"Epoch [{epoch+1}/{epochs}]") as pbar:
                for batch_flow_embs, batch_src_ips, batch_dst_ips, batch_labels in pbar:
                    optimizer.zero_grad()
                    batch_size_actual = batch_flow_embs.size(0)
                    batch_flow_embs = batch_flow_embs.unsqueeze(1) # (B,1,D) 已经是求好的innode_emb了
                    batch_cur_snode_embs = self.Asupernode_emb[batch_src_ips.numpy()]  # (B,D) 当前流所在supernode的emb
                    batch_cur_snode_embs_torch = torch.tensor(batch_cur_snode_embs, dtype=torch.float32).to(self.device)

                    # B度： 找以batch_dst_ips为dst_ip的流所在的supernode_emb
                    batch_B_nb_idxs = self.Bsupernode_flow_ids[batch_dst_ips.numpy()]  # (B, ?) 以dst_ip为dst_ip的流id
                    B_nb_embs = np.zeros((batch_size_actual, 100, self.emb_dim), dtype=np.float32)
                    for i in range(batch_size_actual):
                        if batch_B_nb_idxs[i] is None:
                            B_nb_embs[i][0] = batch_cur_snode_embs[i]
                            continue
                        nb_ids = batch_B_nb_idxs[i][-100:]
                        B_snb_idxs = self.train_data.iloc[nb_ids]['src_ip']
                        B_nb_embs[i][:len(B_snb_idxs)] = self.Asupernode_emb[B_snb_idxs]
                    B_nb_embs = torch.tensor(B_nb_embs, dtype=torch.float32).to(self.device)
                    B_emb = self.B_model(batch_cur_snode_embs_torch.unsqueeze(1), B_nb_embs)  #(B,1,D),(B,N,D)-->(B,1,D)
                    # C度
                    batch_C_nb_idxs = self.Bsupernode_flow_ids[batch_src_ips.numpy()]
                    C_nb_embs = np.zeros((batch_size_actual, 100, self.emb_dim), dtype=np.float32)
                    for i in range(batch_size_actual):
                        if batch_C_nb_idxs[i] is None:
                            C_nb_embs[i][0] = batch_cur_snode_embs[i]
                            continue
                        nb_ids = batch_C_nb_idxs[i][-100:]
                        C_snb_idxs = self.train_data.iloc[nb_ids]['dst_ip']
                        C_nb_embs[i][:len(C_snb_idxs)] = self.Asupernode_emb[C_snb_idxs]
                    C_nb_embs = torch.tensor(C_nb_embs, dtype=torch.float32).to(self.device)
                    C_emb = self.C_model(batch_cur_snode_embs_torch.unsqueeze(1), C_nb_embs)
                    # D度
                    batch_D_nb_idxs = self.Asupernode_flow_ids[batch_dst_ips.numpy()]
                    D_nb_embs = np.zeros((batch_size_actual, 100, self.emb_dim), dtype=np.float32)
                    for i in range(batch_size_actual):
                        if batch_D_nb_idxs[i] is None:
                            D_nb_embs[i][0] = batch_cur_snode_embs[i]
                            continue
                        nb_ids = batch_D_nb_idxs[i][-100:]
                        D_snb_idxs = self.train_data.iloc[nb_ids]['src_ip']
                        D_nb_embs[i][:len(D_snb_idxs)] = self.Asupernode_emb[D_snb_idxs]
                    D_nb_embs = torch.tensor(D_nb_embs, dtype=torch.float32).to(self.device)
                    D_emb = self.D_model(batch_cur_snode_embs_torch.unsqueeze(1), D_nb_embs)
                    
                    snode_wise_emb = torch.cat([B_emb, C_emb, D_emb], dim=-1)  # (B,1, 3D)
                    logits = self.classifier(batch_flow_embs.squeeze(1), snode_wise_emb.squeeze(1))
                    batch_labels = batch_labels.unsqueeze(1).to(self.device)
                    loss = criterion(logits, batch_labels)
                    loss.backward()
                    optimizer.step()
                    # update bar
                    pbar.set_postfix({'loss': loss.item()})
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")

            torch.save(self.innode_model.state_dict(), f'{self.ds_name}_fast_innode_model_epoch{epoch+1}.pth')
            torch.save(self.B_model.state_dict(), f'{self.ds_name}_fast_B_model_epoch{epoch+1}.pth')
            torch.save(self.C_model.state_dict(), f'{self.ds_name}_fast_C_model_epoch{epoch+1}.pth')
            torch.save(self.D_model.state_dict(), f'{self.ds_name}_fast_D_model_epoch{epoch+1}.pth')
            torch.save(self.classifier.state_dict(), f'{self.ds_name}_fast_classifier_epoch{epoch+1}.pth')


        
    def evaluate(self):
        self.innode_model.eval()
        results = []
        with torch.no_grad():
            # for flow_idx in range(len(self.test_data)):
            for flow_idx in tqdm.tqdm(range(len(self.test_data)), desc="Evaluating"):
                flow = self.test_data.iloc[flow_idx]

                src_ip,dst_ip = flow['src_ip'], flow['dst_ip']

                # 处理Asupernode内部
                nb_ids = self.Asupernode_flow_ids[src_ip] # 不包含当前flow
                if nb_ids is None:
                    nb_ids = []
                cur_flow_feat = flow[val_features].values.astype(np.float32)
                cur_flow_feat = torch.tensor(cur_flow_feat, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(self.device)  # (1,1, F)
                A_nbs = self.train_data.iloc[nb_ids][val_features].values
                A_nbs = torch.tensor(A_nbs, dtype=torch.float32).unsqueeze(0).to(self.device)  # (1, N, F)
                innode_emb, new_snode_emb = self.innode_model(cur_flow_feat, A_nbs)  # (1,1, F), (1, N, F) (已经处理了空的情况)
                # 处理与其他supernode的B度（可能为空）
                nb_ids = self.Bsupernode_flow_ids[dst_ip]
                if nb_ids is not None and len(nb_ids)>0:
                    B_snb_idxs = self.train_data.iloc[nb_ids]['src_ip'].unique().tolist()
                    B_snb_emb = self.Asupernode_emb[B_snb_idxs]
                    B_snb_emb = torch.tensor(B_snb_emb, dtype=torch.float32).unsqueeze(0).to(self.device)
                    B_emb = self.B_model(new_snode_emb, B_snb_emb) #(1,1,D),(1,N,D)-->(1,1,D)
                else:
                    B_emb = new_snode_emb
                # 处理与其他supernode的C度（可能为空）
                nb_ids = self.Asupernode_flow_ids[dst_ip]
                if nb_ids is not None and len(nb_ids)>0:
                    C_snb_idxs = self.train_data.iloc[nb_ids]['dst_ip'].unique().tolist()
                    C_snb_emb = self.Asupernode_emb[C_snb_idxs]
                    C_snb_emb = torch.tensor(C_snb_emb, dtype=torch.float32).unsqueeze(0).to(self.device)
                    C_emb = self.C_model(new_snode_emb, C_snb_emb)
                else:
                    C_emb = new_snode_emb
                # 处理与其他supernode的D度（可能为空）
                nb_ids = self.Bsupernode_flow_ids[src_ip]
                if nb_ids is not None and len(nb_ids)>0:
                    D_snb_idxs = self.train_data.iloc[nb_ids]['src_ip'].unique().tolist()
                    D_snb_emb = self.Asupernode_emb[D_snb_idxs]
                    D_snb_emb = torch.tensor(D_snb_emb, dtype=torch.float32).unsqueeze(0).to(self.device)
                    D_emb = self.D_model(new_snode_emb, D_snb_emb)
                else:
                    D_emb = new_snode_emb
                snode_wise_emb = torch.cat([B_emb, C_emb, D_emb], dim=-1)  # (1,1, 3D)
                logits = self.classifier(innode_emb.squeeze(1), snode_wise_emb.squeeze(1))
                predicted = (torch.sigmoid(logits) > 0.5).float()
                results.append((predicted.item()))

        # 计算混淆矩阵
        y_true = self.test_data['label'].values
        y_pred = np.array(results)
        TP = np.sum((y_true == 1) & (y_pred == 1))
        TN = np.sum((y_true == 0) & (y_pred == 0))
        FP = np.sum((y_true == 0) & (y_pred == 1))
        FN = np.sum((y_true == 1) & (y_pred == 0))
        accuracy = (TP + TN) / len(y_true)
        recall = TP / (TP + FN + 1e-6)
        f1 = 2 * TP / (2 * TP + FP + FN + 1e-6)
        fpr = FP / (FP + TN + 1e-6)


        return accuracy, recall, f1, fpr
    

class GATTrainer:
    def __init__(self,ds_name, train_data, test_data, Asupernode_flow_idxs, Asupernode_emb, Bsupernode_flow_idxs, innode_idxs,emb_dim=64, device='cpu'):
        self.ds_name = ds_name
        self.train_data = train_data
        self.test_data = test_data
        self.Asupernode_flow_ids = Asupernode_flow_idxs
        self.Asupernode_emb = Asupernode_emb
        self.Bsupernode_flow_ids = Bsupernode_flow_idxs
        self.innode_idxs = innode_idxs
        self.emb_dim = emb_dim

        self.device = device

        self.innode_model = InnodeModel(input_dim=len(val_features),emb_dim=self.emb_dim, n_heads=1,dropout=0.1).to(self.device)
        self.classifier = nn.Linear(self.emb_dim, 1).to(device)

    def slowTrain(self, epochs=10,batch_size = 64, lr=0.001):
        optimizer = torch.optim.Adam(self.innode_model.parameters(), lr=lr)
        criterion = nn.BCEWithLogitsLoss() # 内部自动做sigmoid


        print("Starting slow training...")
        for epoch in range(epochs):
            self.innode_model.train()
            # bar
            with tqdm.tqdm(total=len(self.train_data)) as pbar:
                for start_idx in range(0, len(self.train_data), batch_size):
                    optimizer.zero_grad()
                    end_idx = min(start_idx + batch_size, len(self.train_data))
                    for flow_idx in range(start_idx, end_idx):
                        flow = train_data.iloc[flow_idx]

                        src_ip,dst_ip = flow['src_ip'], flow['dst_ip']
                        flow_innode_idx = self.innode_idxs[flow_idx]

                        # 处理Asupernode内部
                        nb_ids = self.Asupernode_flow_ids[src_ip][:flow_innode_idx] # 不包含当前flow
                        cur_flow_feat = flow[val_features].values.astype(np.float32)
                        cur_flow_feat = torch.tensor(cur_flow_feat, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(self.device)  # (1,1, F)
                        
                        A_nbs = self.train_data.iloc[nb_ids][val_features].values
                        A_nbs = torch.tensor(A_nbs, dtype=torch.float32).unsqueeze(0).to(self.device)  # (1, N, F)
                        innode_emb, _ = self.innode_model(cur_flow_feat, A_nbs)  # (1,1, F), (1, N, F) (已经处理了空的情况)

                        logits = self.classifier(innode_emb.squeeze(1))
                        label = torch.tensor([[flow['label']]], dtype=torch.float32).to(self.device)
                        loss = criterion(logits, label)
                        # print(f"flow idx {flow_idx}, logits: {logits.item():.4f}, label: {label.item()}, loss: {loss.item():.4f}")

                    loss.backward()
                    optimizer.step()
                    # update bar
                    pbar.update(end_idx - start_idx)
                    pbar.set_description(f"Epoch [{epoch+1}/{epochs}] Loss: {loss.item():.4f}")

            print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")
            # 保存模型
            torch.save(self.innode_model.state_dict(), f'{self.ds_name}_gat_model_epoch{epoch+1}.pth')
            torch.save(self.classifier.state_dict(), f'{self.ds_name}_gat_classifier_epoch{epoch+1}.pth')
    

    def load_model(self, innode_model_name, classifier_name):
        try:
            self.innode_model.load_state_dict(torch.load(innode_model_name, map_location=self.device))
            self.classifier.load_state_dict(torch.load(classifier_name, map_location=self.device))
        except Exception as e:
            print(f"Error loading models: {e}")
            return
        print("Models loaded successfully.")


    def evaluate(self):
        self.innode_model.eval()
        results = []
        with torch.no_grad():
            # for flow_idx in range(len(self.test_data)):
            for flow_idx in tqdm.tqdm(range(len(self.test_data)), desc="Evaluating"):
                flow = self.test_data.iloc[flow_idx]

                src_ip,dst_ip = flow['src_ip'], flow['dst_ip']

                # 处理Asupernode内部
                nb_ids = self.Asupernode_flow_ids[src_ip] # 不包含当前flow
                if nb_ids is None:
                    nb_ids = []
                cur_flow_feat = flow[val_features].values.astype(np.float32)
                cur_flow_feat = torch.tensor(cur_flow_feat, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(self.device)  # (1,1, F)
                A_nbs = self.train_data.iloc[nb_ids][val_features].values
                A_nbs = torch.tensor(A_nbs, dtype=torch.float32).unsqueeze(0).to(self.device)  # (1, N, F)
                innode_emb, new_snode_emb = self.innode_model(cur_flow_feat, A_nbs)  # (1,1, F), (1, N, F) (已经处理了空的情况)
                
                logits = self.classifier(innode_emb.squeeze(1))
                predicted = (torch.sigmoid(logits) > 0.5).float()
                results.append((predicted.item()))

        # 计算混淆矩阵
        y_true = self.test_data['label'].values
        y_pred = np.array(results)
        TP = np.sum((y_true == 1) & (y_pred == 1))
        TN = np.sum((y_true == 0) & (y_pred == 0))
        FP = np.sum((y_true == 0) & (y_pred == 1))
        FN = np.sum((y_true == 1) & (y_pred == 0))
        accuracy = (TP + TN) / len(y_true)
        recall = TP / (TP + FN + 1e-6)
        f1 = 2 * TP / (2 * TP + FP + FN + 1e-6)
        fpr = FP / (FP + TN + 1e-6)


        return accuracy, recall, f1, fpr
    

if __name__=='__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    comments=''

    difficulty = 'hard'  # 'easy' or 'hard'
    base_path = 'flows'
    # with open(f'{base_path}/{difficulty}_datasets.txt', 'r') as f:
        # files = f.read().splitlines()
    files = ['ackport_ipv4_flow_data.csv']

    for file_name in files:
        if file_name.endswith('.csv'):
            print(f"Processing file: {file_name}")
            # ds_name: _ipv前面的内容
            ds_name = file_name.split('_ipv')[0]

            # 以float形式读取数据
            data = pd.read_csv(os.path.join(base_path, file_name), low_memory=True, sep=',')
            data = data.dropna().reset_index(drop=True)

            # attack_idx = data.index[data['label']==1].tolist()
            # first_attack_idx = attack_idx[0]
            # last_attack_idx = attack_idx[-1]
            # data = data[max(first_attack_idx-200,0):min(last_attack_idx+200,len(data))].reset_index(drop=True)
            data = data[-20000:].reset_index(drop=True)  # 只取最后的200000条数据

            print(f"Data shape after trimming: {data.shape}")
            print(f"Attack ratio after trimming: {data['label'].sum()/len(data):.4f}")
            # attack_ratios = []
            # for start_idx in range(0, len(data), 10000):
            #     end_idx = min(start_idx + 10000, len(data))
            #     chunk = data.iloc[start_idx:end_idx]
            #     attack_ratio = chunk['label'].sum() / len(chunk)
            #     print(f"Chunk {start_idx}-{end_idx}: Attack ratio: {attack_ratio:.4f}")
            #     attack_ratios.append(attack_ratio)

            # # 用attack ratio最高的100000条数据进行训练和测试
            # max_ratio_idx = np.argmax(attack_ratios)
            # start_idx = max_ratio_idx * 10000
            # end_idx = min(start_idx + 10000, len(data))
            # data = data.iloc[start_idx:end_idx].reset_index(drop=True)

            # 看有多少不同的srcIP和dstIP
            # src_ip_unique = data['src_ip'].nunique()
            # dst_ip_unique = data['dst_ip'].nunique()
            # print(f"Unique src_ip: {src_ip_unique}, Unique dst_ip: {dst_ip_unique}")
            # # 所有不同的IP数量
            # ip_unique = len(pd.unique(data[['src_ip', 'dst_ip']].values.ravel('K')))
            # print(f"Total unique IPs: {ip_unique}")

            # 给ip重新编号
            all_ips = pd.unique(data[['src_ip', 'dst_ip']].values.ravel('K'))
            ip_to_idx = {ip: idx for idx, ip in enumerate(all_ips)}
            data['src_ip'] = data['src_ip'].map(ip_to_idx)
            data['dst_ip'] = data['dst_ip'].map(ip_to_idx)


            # 按first_ts排序
            data = data.sort_values(by='first_ts').reset_index(drop=True)
            

            # min-max归一化
            # for feature in val_features:
            #     min_val = data[feature].min()
            #     max_val = data[feature].max()
            #     data[feature] = (data[feature] - min_val) / (max_val - min_val + 1e-6)
            # z-score归一化
            for feature in val_features:
                mean_val = data[feature].mean()
                std_val = data[feature].std()
                data[feature] = (data[feature] - mean_val) / (std_val + 1e-6)


            # 分割训练集和测试集
            split_idx = int(0.7 * len(data))
            train_data = data.iloc[:split_idx].reset_index(drop=True)
            test_data = data.iloc[split_idx:].reset_index(drop=True)

            # 计算data中最大的src_ip和dst_ip
            max_src_ip = data['src_ip'].max()
            max_dst_ip = data['dst_ip'].max()
            max_ip = max(max_src_ip, max_dst_ip)
            print(f"Max IP index: {max_ip}")

            # exit()
            
            start = time.time()
            Asupernode_flow_idxs = np.array([None] * (max_ip+1))
            Asupernode_emb = np.array([np.zeros(64) for _ in range(max_ip+1)])
            innode_idxs = np.array([-1] * len(train_data))
            Bsupernode_flow_idxs = np.array([None] * (max_ip+1))
            print(f"Pre-allocation took {time.time()-start:.2f} seconds.")
            
            # 把train_data按src_ip分组
            start = time.time()
            grouped = train_data.groupby('src_ip')
            for src_ip, group in tqdm.tqdm(grouped, total=len(grouped), desc="Grouping by src_ip"):
                Asupernode_flow_idxs[src_ip] = group.index.tolist()
                # 记录每个flow的innode_idx
                innode_idxs[group.index] = range(len(group))
            print(f"Grouping by src_ip took {time.time()-start:.2f} seconds.")

            # 把train_data按dst_ip分组
            start = time.time()
            grouped = train_data.groupby('dst_ip')
            for dst_ip, group in tqdm.tqdm(grouped, total=len(grouped), desc="Grouping by dst_ip"):
                Bsupernode_flow_idxs[dst_ip] = group.index.tolist()
            print(f"Grouping by dst_ip took {time.time()-start:.2f} seconds.")


            # trainer = Trainer(ds_name,train_data, test_data, Asupernode_flow_idxs, Asupernode_emb, Bsupernode_flow_idxs,innode_idxs, device=device,emb_dim=64)
            trainer = GATTrainer(ds_name,train_data, test_data, Asupernode_flow_idxs, Asupernode_emb, Bsupernode_flow_idxs,innode_idxs, device=device,emb_dim=64)
            trainer.slowTrain(epochs=3, batch_size=64, lr=0.001)
            # trainer.load_model(f'{ds_name}_gat_model_epoch3.pth', f'{ds_name}_gat_classifier_epoch3.pth')
            # trainer.fastTrain(epochs=20,batch_size=128, lr=0.01)
            # trainer.load_models('innode_model_epoch1.pth', 'B_model_epoch1.pth', 'C_model_epoch1.pth', 'D_model_epoch1.pth')
            acc, recall, f1, fpr = trainer.evaluate()
            print(f"Results for {ds_name} - Accuracy: {acc*100:.2f}%, Recall: {recall*100:.2f}%, F1-score: {f1*100:.2f}%, FPR: {fpr*100:.2f}%")
            

            with open(f'Aegis_results_{difficulty}.csv', 'a+') as f:
                f.write(f"{ds_name}, {acc:.4f}, {recall:.4f}, {f1:.4f}, {fpr:.4f}, {comments}\n")




