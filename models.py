import torch
import torch.nn as nn
import torch.nn.functional as F

class myCausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        # 线性投影
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.scale = self.d_k ** 0.5

    def forward(self, x):
        """
        x: (batch, seq_len, d_model)
        """
        B, T, C = x.shape

        # 线性变换 + 分头
        q = self.w_q(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)  # (B, H, T, D)
        k = self.w_k(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        v = self.w_v(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)

        # 缩放点积注意力
        att = (q @ k.transpose(-2, -1)) / self.scale  # (B, H, T, T)

        # 因果掩码：上三角为 -inf
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        att = att.masked_fill(mask, float('-inf'))

        att = F.softmax(att, dim=-1)
        att = self.dropout(att)

        y = att @ v  # (B, H, T, D)
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # 合并头

        return self.w_o(y)
    

class FlowEmbedder(nn.Module):
    def __init__(self,input_dim, embed_dim, num_heads, output_dim, dropout=0.0, bias=True, add_bias_kv=False, add_zero_attn=False, kdim=None, vdim=None, batch_first=False):
        super().__init__()
        self.linear = nn.Linear(input_dim, embed_dim)
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, bias=bias, add_bias_kv=add_bias_kv, add_zero_attn=add_zero_attn, kdim=kdim, vdim=vdim, batch_first=batch_first)
        self.output_linear = nn.Linear(embed_dim, output_dim)
        self.relu = nn.ReLU()


    def forward(self, sequence, need_weights=False):
        sequence = self.linear(sequence)
        attn_mask = torch.triu(torch.ones(sequence.size(1), sequence.size(1), device=sequence.device), diagonal=1).bool()
        att_emb = self.attention(query = sequence, key = sequence, value = sequence, key_padding_mask=None, need_weights=need_weights, attn_mask=attn_mask, average_attn_weights=True, is_causal=True)
        output = self.output_linear(att_emb[0])
        output = self.relu(output)


class StructEmbedder(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, output_dim)


    def forward(self, x):
        x = self.fc1(x)

        return x
        


class Classifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x