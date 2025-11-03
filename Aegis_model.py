import torch
import torch.nn as nn
import torch.nn.functional as F

class myMultiheadAttention(nn.Module):
    def __init__(self,  input_dim,emb_dim, n_heads, dropout=0.1):
        super().__init__()
        assert emb_dim % n_heads == 0
        self.input_dim = input_dim
        self.n_heads = n_heads
        self.d_k = emb_dim // n_heads

        # 线性投影
        self.w_q = nn.Linear(input_dim, emb_dim)
        self.w_k = nn.Linear(input_dim, emb_dim)
        self.w_v = nn.Linear(input_dim, emb_dim)
        self.w_o = nn.Linear(emb_dim, emb_dim)

        self.dropout = nn.Dropout(dropout)
        self.scale = self.d_k ** 0.5

    def forward(self, q, k, causal=False):
        """
        q: (batch, target_size, input_dim)
        k: (batch, context_size, input_dim)
        v: (batch, context_size, input_dim)
        """
        B, Qlen, C = q.shape
        # 线性变换 + 分头
        q = self.w_q(q)

        if k.dim()!=3 or k.shape[1]==0:
            # 空的k,v
            return self.w_o(q), q
        
        v = k.clone()
        T = k.shape[1]
        q = q.view(B, Qlen, self.n_heads, self.d_k).transpose(1, 2)  # (B, H, T, D)
        k = self.w_k(k).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        v = self.w_v(v).view(B, T, self.n_heads, self.d_k).transpose(1, 2)

        # 缩放点积注意力
        att = (q @ k.transpose(-2, -1)) / self.scale  # (B, H, T, T)

        # 因果掩码：上三角为 -inf
        if causal:
            assert Qlen == T
            mask = torch.triu(torch.ones(T, T, device=q.device), diagonal=1).bool()
            att = att.masked_fill(mask, float('-inf'))

        att = F.softmax(att, dim=-1)
        att = self.dropout(att)

        y = att @ v  # (B, H, Qlen, D)
        y = y.transpose(1, 2).contiguous().view(B, Qlen, self.n_heads*self.d_k)  # 合并头

        # snode_emb = 对v在T上取平均
        snode_emb = v.mean(dim=2).transpose(1,2).contiguous().view(B, 1, self.n_heads * self.d_k)

        return self.w_o(y), snode_emb

class GAT_plus(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.w = nn.Linear(input_dim, hidden_dim)
        # 注意力网络
        self.attn = nn.Linear(2*hidden_dim, 1)
        self.attn_relu = nn.LeakyReLU(negative_slope=0.2)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, target, neighbours, causal=False):
        assert target.dim()==3  # (batch_size,1,input_dim) 
        assert neighbours.dim()==3  # (batch_size,num_neighbours,input_dim)

        trans_target = self.w(target)

        if neighbours.shape[1]==0:
            return trans_target,trans_target
        
        trans_neighbours = self.w(neighbours)
        
        trans_target_exp = trans_target.expand(trans_target.shape[0],trans_neighbours.shape[1],trans_target.shape[2])
        
        # print(f"trans_target_exp shape: {trans_target_exp.shape}, trans_neighbours shape: {trans_neighbours.shape}")
        combined = torch.cat([trans_target_exp,trans_neighbours], dim=-1)

        # 计算注意力系数
        ori_attn_coeff = self.attn_relu(self.attn(combined))
        attn_coeff = self.softmax(ori_attn_coeff)
        # print(f"Attention coefficients shape: {attn_coeff.shape}")  # 打印注意力系数的形状

        # 将注意力系数应用到邻居节点上
        # attn_coeff: (batch_size, num_neighbours, 1)
        # neighbours: (batch_size, num_neighbours, hidden_dim)
        # res: (batch_size, hidden_dim)
        flow_emb = torch.sum(attn_coeff * trans_neighbours, dim=-2).unsqueeze(-2)
        # print(f"Neighbour embeddings shape: {flow_emb.shape}")
        
        # emb = torch.cat((nb_emb,trans_target), dim=-1)
        # print(f"emb shape: {emb.shape}")

        # snode_emb : (trans_target +  trans_neighbours之和)的平均
        snode_emb = (trans_target + torch.sum(trans_neighbours, dim=-2))/(trans_neighbours.shape[-2]+1)
        # print(f"snode_emb shape: {snode_emb.shape}")


        return flow_emb, snode_emb
    

class InnodeModel(nn.Module):
    def __init__(self, input_dim,emb_dim, n_heads, dropout=0.1 ):
        super(InnodeModel, self).__init__()
        # self.attention = myMultiheadAttention(input_dim= input_dim, emb_dim=emb_dim, n_heads=n_heads, dropout=0.1)
        self.attention = GAT_plus(input_dim=input_dim, hidden_dim=emb_dim)

    def forward(self, target, context,causal=False):
        """
        target: (B, 1, input_dim)
        context: (B, N, input_dim)
        causal: bool, used only when target.shape[1]>1
        """
        assert target.dim()==3 and context.dim()==3


        if target.shape[1]==1:
            att_output, snode_emb = self.attention(target, context, causal=False)
        else:
            att_output, snode_emb = self.attention(target, target, causal=causal)
        
        return att_output, snode_emb
        
class NodeModel(nn.Module):
    def __init__(self, input_dim,emb_dim, n_heads, dropout=0.1 ):
        super(NodeModel, self).__init__()
        # self.attention = myMultiheadAttention(input_dim= input_dim, emb_dim=emb_dim, n_heads=n_heads, dropout=0.1)
        self.attention = GAT_plus(input_dim=input_dim, hidden_dim=emb_dim)

    def forward(self, snode_emb, B_snb_emb):
        """
        snode_emb: (B, 1, input_dim)
        B_snb_emb: (B, M, input_dim)
        """
        assert snode_emb.dim()==3 and B_snb_emb.dim()==3

        att_output, _ = self.attention(snode_emb, B_snb_emb, causal=False)
        return att_output

class Classifier(nn.Module):
    def __init__(self, emb_dim, output_dim):
        super().__init__()
        self.flow_fc = nn.Linear(emb_dim, emb_dim)
        self.snode_fc = nn.Linear(3*emb_dim, emb_dim)
        self.fc1 = nn.Linear(2*emb_dim, emb_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(emb_dim, output_dim)
        

    def forward(self, flow_emb, snode_emb):
        flow_emb = self.flow_fc(flow_emb)
        snode_emb = self.snode_fc(snode_emb)
        x = torch.cat([flow_emb, snode_emb], dim=-1)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x