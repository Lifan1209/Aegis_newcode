# 观察每个ip关联的流的特征分布
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

def see_samesrc_dist_iomt(base_path, file_name):
    data = pd.read_csv(os.path.join(base_path, file_name), low_memory=True, sep=',')
    # 去掉nan
    data = data.dropna()

    non_value_cols = ['Flow ID','Src IP','Src Port','Dst IP','Dst Port','Protocol','Timestamp','Attack Name','Label']

    # non_value_data = data[non_value_cols]
    # value_data = data.drop(columns=non_value_cols)
    # # normalization
    # value_data = (value_data - value_data.mean()) / value_data.std()
    # # 恢复非数值列
    # data = pd.concat([non_value_data, value_data], axis=1)
    # 根据Src IP分组
    grouped = data.groupby('Src IP')

    # 找20个包含恶意流量的Src IP
    sel_src_ip = []
    for src_ip, group in grouped:
        if len(group) > 30:
            sel_src_ip.append(src_ip)
        if len(sel_src_ip) >= 20:
            break
    print(f"Selected malicious Src IP: {sel_src_ip}")
    # 绘制这些Src IP的流的特征分布,4行5列子图
    plt.figure(figsize=(30, 24))
    plt.suptitle(f'Malicious Src IP feature distribution', fontsize=20)
    for src_ip in sel_src_ip:
        group = grouped.get_group(src_ip)
        print(group.head())
        # 如果group太大，随机采样200个点
        if len(group) > 50:
            group = group.sample(n=50, random_state=42)
        features = group.drop(columns=non_value_cols)
        # print(features.head())
        # 使用TSNE降维到2维
        tsne = TSNE(n_components=2, random_state=42, perplexity=20)
        features_2d = tsne.fit_transform(features)
        plt.subplot(4, 5, sel_src_ip.index(src_ip) + 1)
        plt.scatter(features_2d[:, 0], features_2d[:, 1],c=features.index, cmap='coolwarm', alpha=0.7)
        plt.title(f'{src_ip}')
    plt.tight_layout()
    plt.savefig(f'{base_path}/figures/src_ip_dist_{file_name[:-4]}_malicious.png')




    

def see_samesrc_dist(base_path, file_name,):
    # 读取数据
    data = pd.read_csv(os.path.join(base_path, file_name), low_memory=True, sep=',')

    # print(data.columns)

    # 计算恶意流量数量
    malicious_count = data[data['label'] == 1].shape[0]
    print(f"Malicious flows count: {malicious_count}")
    if malicious_count < 100:
        print(f"Skipping {file_name} due to insufficient malicious flows.")
        return None, None, None

    # 对除了label, first_ts, last_ts之外的所有列进行归一化
    label, first_ts, last_ts, src_ip, dst_ip, src_port, dst_port, protocol = data['label'], data['first_ts'], data['last_ts'], data['src_ip'], data['dst_ip'], data['src_port'], data['dst_port'], data['protocol']
    data = data.drop(columns=['label', 'first_ts', 'last_ts', 'src_ip', 'dst_ip', 'src_port', 'dst_port', 'protocol'])
    # normalization
    data = (data - data.mean()) / data.std()
    # 恢复label, first_ts, last_ts
    data['label'] = label
    data['first_ts'] = first_ts
    data['last_ts'] = last_ts
    data['src_ip'] = src_ip
    data['dst_ip'] = dst_ip
    data['src_port'] = src_port
    data['dst_port'] = dst_port
    data['protocol'] = protocol

    # 根据src_ip分组
    grouped = data.groupby('src_ip')
    # 打印group的description
    # print(grouped.describe())


    useful_features = ['packet_ct', 'sum_bytes', 'duration', 'avg_interval', 'min_interval', 'max_interval', 'avg_packet_len','min_packet_len', 'max_packet_len']

    # 找20个包含恶意流量的src_ip
    mal_src_ip = []
    for src_ip, group in grouped:
        if group['label'].sum() > 20 and len(group) > 30:
            mal_src_ip.append(src_ip)
        if len(mal_src_ip) >= 20:
            break
    print(f"Selected malicious src_ip: {mal_src_ip}")
    # 绘制这些src_ip的流的特征分布,4行5列子图
    plt.figure(figsize=(30, 24))
    plt.suptitle(f'Malicious src_ip feature distribution', fontsize=20)
    for src_ip in mal_src_ip:
        group = grouped.get_group(src_ip)
        # print(group.head())
        # 如果group太大，随机采样200个点
        if len(group) > 500:
            group = group.sample(n=500, random_state=42)
        labels = group['label']
        features = group[useful_features]
        print(features.head())
        # 使用TSNE降维到2维
        tsne = TSNE(n_components=2, random_state=42, perplexity=20)
        features_2d = tsne.fit_transform(features)
        plt.subplot(4, 5, mal_src_ip.index(src_ip) + 1)
        plt.scatter(features_2d[:, 0], features_2d[:, 1], c=labels, cmap='coolwarm', alpha=0.7)
        plt.title(f'{src_ip}')
    plt.tight_layout()
    plt.savefig(f'src_ip_dist_{file_name[:-4]}_malicious.png')
    
    # 再找20个纯良的src_ip  
    ben_src_ip = []
    for src_ip, group in grouped:
        if group['label'].sum() == 0 and len(group) > 30:
            ben_src_ip.append(src_ip)
        if len(ben_src_ip) >= 20:
            break
    print(f"Selected benign src_ip: {ben_src_ip}")
    # 绘制这些src_ip的流的特征分布,4行5列子图
    plt.figure(figsize=(30, 24))
    plt.suptitle(f'Benign src_ip feature distribution', fontsize=20)
    for src_ip in ben_src_ip:
        group = grouped.get_group(src_ip)
        if len(group) > 500:
            group = group.sample(n=500, random_state=42, perplexity=20)
        labels = group['label']
        features = group[useful_features]
        # 使用TSNE降维到2维
        tsne = TSNE(n_components=2, random_state=42)
        features_2d = tsne.fit_transform(features)
        plt.subplot(4, 5, ben_src_ip.index(src_ip) + 1)
        plt.scatter(features_2d[:, 0], features_2d[:, 1], c=labels, cmap='coolwarm', alpha=0.7)
        plt.title(f'{src_ip}')
    plt.tight_layout()
    plt.savefig(f'src_ip_dist_{file_name[:-4]}_benign.png')
    

def see_deg_dist(base_path, file_name):
    data = pd.read_csv(os.path.join(base_path, file_name), low_memory=True, sep=',')
    # 计算每个src_ip的度
    src_ip_counts = data['src_ip'].value_counts()

    # 只保留degree<2000的
    normal_src_ip_counts = src_ip_counts[src_ip_counts < 500]
    plt.figure(figsize=(10, 6))
    plt.hist(normal_src_ip_counts, bins=50, log=True)
    plt.title(f'Src IP Degree Distribution in {file_name}')
    plt.xlabel('Degree (Number of Flows)')
    plt.ylabel('Count')
    plt.savefig(f'out_degree_dist_{file_name[:-4]}.png')

    in_deg = data['dst_ip'].value_counts()
    # 只保留degree<2000的
    normal_in_deg = in_deg[in_deg < 500]
    plt.figure(figsize=(10, 6))
    plt.hist(normal_in_deg, bins=50, log=True)
    plt.title(f'Dst IP Degree Distribution in {file_name}')
    plt.xlabel('Degree (Number of Flows)')
    plt.ylabel('Count')
    plt.savefig(f'in_degree_dist_{file_name[:-4]}.png')


def see_att_ratio(base_path, file_name):
    data = pd.read_csv(os.path.join(base_path, file_name), low_memory=True, sep=',')
    # 计算每10000条流的攻击流量比例
    att_ratios = []
    for i in range(0, len(data), 10000):
        chunk = data.iloc[i:i+10000]
        att_count = chunk[chunk['label'] == 1].shape[0]
        att_ratio = att_count / chunk.shape[0]
        att_ratios.append(att_ratio)
    
    # 绘制攻击比例随时间变化的曲线,bar
    plt.figure(figsize=(12, 6))
    plt.bar(range(len(att_ratios)), att_ratios, width=0.8, color='skyblue', alpha=0.7)
    plt.title(f'Attack Ratio Over batch in {file_name}')
    plt.xlabel('Batch')
    plt.ylabel('Attack Ratio')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f'attack_ratio_{file_name[:-4]}.png')




if __name__=='__main__':
    difficulty = 'hard'  # 'easy' or 'hard'

    base_path = 'flows'
    # # files = os.listdir(base_path)
    # # files = ['lrtcpdos05_ipv4_flow_data.csv','lrtcpdos10_ipv4_flow_data.csv']
    with open(f'flows/{difficulty}_datasets.txt', 'r') as f:
        files = f.read().splitlines()


    # for file_name in files:
    #     if file_name.endswith('_ipv4_flow_data.csv'):
    #         print(f"Processing file: {file_name}")
    #         try:
    #             see_samesrc_dist(base_path, file_name)
    #         except Exception as e:
    #             print(f"Error processing file {file_name}: {e}")
    #             continue
    # base_path = '../../data/CIC_IoT_BCCC_NRC_2024/CIC-BCCC-NRC-IoMT-2024'
    # files = os.listdir(base_path)
    # files = ['Benign Traffic.csv']
    for file_name in files:
        if file_name.endswith('.csv'):
            print(f"Processing file: {file_name}")
            # see_samesrc_dist_iomt(base_path, file_name)
            # see_deg_dist(base_path, file_name)
            see_att_ratio(base_path, file_name)
