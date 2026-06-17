from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
import copy
import torch
import torch.nn as nn
from torch.nn import Dropout, Softmax, Conv2d, LayerNorm
from torch.nn.modules.utils import _pair


class Spatial_Embeddings(nn.Module):
    def __init__(self, cfg, patch_size, image_size, input_channels):
        super(Spatial_Embeddings, self).__init__()

        image_size = _pair(image_size)
        patch_size = _pair(patch_size)

        grid_h = image_size[0] // patch_size[0]
        grid_w = image_size[1] // patch_size[1]
        total_patches = grid_h * grid_w

        embed_dim = cfg.transformer["embedding_channels"]

        self.proj = Conv2d(
            in_channels=input_channels,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

        self.pos_embed = nn.Parameter(
            torch.zeros(1, total_patches, embed_dim)
        )

    def forward(self, inputs):
        if inputs is None:
            return None

        feat = self.proj(inputs)                  # (B, C, H', W')
        feat = feat.flatten(start_dim=2)          # (B, C, N)
        feat = feat.permute(0, 2, 1)              # (B, N, C)

        return feat + self.pos_embed


class Attention(nn.Module):
    def __init__(self, cfg, channel_count):
        super().__init__()

        #  Sizes 
        self.kv_spatial = cfg.KV_size_S
        self.kv_channel = cfg.KV_size
        self.channel_count = channel_count

        self.heads = cfg.transformer["num_heads"]
        self.head_dim = self.kv_spatial // self.heads

        embed_dim = cfg.transformer["embedding_channels"]

        # Spatial Queries 
        self.q_layers = nn.ModuleList([
            nn.Linear(embed_dim, embed_dim, bias=False)
            for _ in range(4)
        ])

        #  Shared KV (Spatial) 
        self.k_layer = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_layer = nn.Linear(embed_dim, embed_dim, bias=False)

        # Channel-wise KV 
        self.qc = nn.Linear(self.kv_channel, self.kv_channel, bias=False)
        self.kc = nn.Linear(self.kv_channel, self.kv_channel, bias=False)
        self.vc = nn.Linear(self.kv_channel, self.kv_channel, bias=False)

        #  Normalization 
        self.inst_norm_ch = nn.InstanceNorm2d(1)
        self.inst_norm_sp = nn.InstanceNorm2d(self.heads)

        self.softmax = Softmax(dim=-1)
        self.norm_final = LayerNorm(self.kv_spatial, eps=1e-6)

        #  Output Projections 
        self.out_layers = nn.ModuleList([
            nn.Linear(embed_dim, embed_dim, bias=False)
            for _ in range(4)
        ])

        #  Dropouts 
        drop_rate = cfg.transformer["attention_dropout_rate"]
        self.drop_attn = Dropout(drop_rate)
        self.drop_proj = Dropout(drop_rate)

    #  Multi-head reshape 
    def reshape_heads(self, tensor):
        b, n, c = tensor.size()
        tensor = tensor.view(b, n, self.heads, self.head_dim)
        return tensor.permute(0, 2, 1, 3)

    def forward(self, e1, e2, e3, e4, e_ch):

        # Channel Feature Attention (CFA)
        qc = self.qc(e_ch)
        kc = self.kc(e_ch)
        vc = self.vc(e_ch)

        attn_ch = torch.matmul(qc.transpose(-1, -2), kc)
        attn_ch = attn_ch.unsqueeze(1)

        attn_ch = self.softmax(self.inst_norm_ch(attn_ch)).squeeze(1)
        attn_ch = self.drop_attn(attn_ch)

        ctx_ch = torch.matmul(attn_ch, vc.transpose(-1, -2))
        ctx_ch = ctx_ch.transpose(-1, -2)

        chunks = torch.split(ctx_ch, self.kv_channel // 4, dim=2)
        kv_spatial = torch.cat(chunks, dim=1)

        # Spatial Self Attention (SSA)
        q_list = [layer(x) for layer, x in zip(self.q_layers, (e1, e2, e3, e4))]

        k = self.k_layer(kv_spatial)
        v = self.v_layer(kv_spatial)

        q_heads = [self.reshape_heads(q) for q in q_list]
        k_heads = self.reshape_heads(k).transpose(-1, -2)
        v_heads = self.reshape_heads(v)

        attn_maps = [torch.matmul(qh, k_heads) for qh in q_heads]
        attn_maps = [self.softmax(self.inst_norm_sp(a)) for a in attn_maps]
        attn_maps = [self.drop_attn(a) for a in attn_maps]

        ctx_list = [torch.matmul(a, v_heads) for a in attn_maps]

        ctx_list = [
            ctx.permute(0, 2, 1, 3).contiguous().view(ctx.size(0), ctx.size(2), -1)
            for ctx in ctx_list
        ]

        out = [proj(ctx) for proj, ctx in zip(self.out_layers, ctx_list)]
        out = [self.drop_proj(o) for o in out]

        return tuple(out)


class Mlp(nn.Module):
    def __init__(self, cfg, input_dim, hidden_dim):
        super().__init__()

        self.lin1 = nn.Linear(input_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, input_dim)

        self.activation = nn.GELU()
        self.drop = Dropout(cfg.transformer["dropout_rate"])

        self._initialize_parameters()

    def _initialize_parameters(self):
        nn.init.xavier_uniform_(self.lin1.weight)
        nn.init.xavier_uniform_(self.lin2.weight)

        nn.init.normal_(self.lin1.bias, std=1e-6)
        nn.init.normal_(self.lin2.bias, std=1e-6)

    def forward(self, inp):
        out = self.lin1(inp)
        out = self.activation(out)
        out = self.drop(out)

        out = self.lin2(out)
        out = self.drop(out)

        return out


class Block_ViT(nn.Module):
    def __init__(self, cfg, channel_count):
        super().__init__()

        embed_dim = cfg.transformer["embedding_channels"]
        expand = cfg.expand_ratio

        # Attention Normalization 
        self.norm_attn_list = nn.ModuleList([
            LayerNorm(embed_dim, eps=1e-6) for _ in range(4)
        ])
        self.norm_kv_spatial = LayerNorm(cfg.KV_size_S, eps=1e-6)
        self.norm_kv_channel = LayerNorm(cfg.KV_size, eps=1e-6)

        #  Attention Module 
        self.attention = Attention(cfg, channel_count)

        #  FFN Normalization 
        self.norm_ffn_list = nn.ModuleList([
            LayerNorm(embed_dim, eps=1e-6) for _ in range(4)
        ])

        #  Feedforward Networks 
        hidden_dim = embed_dim * expand
        self.ffn_layers = nn.ModuleList([
            Mlp(cfg, embed_dim, hidden_dim) for _ in range(4)
        ])

    def forward(self, e1, e2, e3, e4):
        #  Save residuals
        residuals = [e1, e2, e3, e4]

        #  Build channel embedding 
        emb_list = [x for x in (e1, e2, e3, e4) if x is not None]
        emb_channel = torch.cat(emb_list, dim=2)

        #  Normalize attention inputs 
        normed_inputs = [
            norm(x) for norm, x in zip(self.norm_attn_list, (e1, e2, e3, e4))
        ]
        emb_channel = self.norm_kv_channel(emb_channel)

        # Attention 
        out1, out2, out3, out4 = self.attention(*normed_inputs, emb_channel)

        #Residual add 
        attn_outputs = [
            r + o for r, o in zip(residuals, (out1, out2, out3, out4))
        ]

        #FFN stage 
        ffn_residuals = attn_outputs.copy()

        ffn_inputs = [
            norm(x) for norm, x in zip(self.norm_ffn_list, attn_outputs)
        ]

        ffn_outputs = [
            ffn(x) for ffn, x in zip(self.ffn_layers, ffn_inputs)
        ]

        final_outputs = [
            res + out for res, out in zip(ffn_residuals, ffn_outputs)
        ]

        return tuple(final_outputs)


class Encoder(nn.Module):
    def __init__(self, cfg, channel_count):
        super().__init__()

        embed_dim = cfg.transformer["embedding_channels"]
        num_blocks = cfg.transformer["num_layers"]

        # Stack of ViT Blocks 
        base_block = Block_ViT(cfg, channel_count)
        self.blocks = nn.ModuleList([
            copy.deepcopy(base_block) for _ in range(num_blocks)
        ])

        # Final Normalization 
        self.final_norms = nn.ModuleList([
            LayerNorm(embed_dim, eps=1e-6) for _ in range(4)
        ])

    def forward(self, e1, e2, e3, e4):
        #  Sequential block pass 
        for blk in self.blocks:
            e1, e2, e3, e4 = blk(e1, e2, e3, e4)

        #  Final LayerNorm per stream 
        outputs = [
            norm(x) for norm, x in zip(self.final_norms, (e1, e2, e3, e4))
        ]

        return tuple(outputs)


class DAT(nn.Module):
    def __init__(self, cfg, image_size, channel_list, patch_sizes):
        super().__init__()

        #  Patch sizes per stage 
        self.patch_sizes = list(patch_sizes)

        #  Spatial Embedding Modules 
        self.embed_modules = nn.ModuleList([
            Spatial_Embeddings(cfg, self.patch_sizes[0], image_size=image_size,    input_channels=channel_list[0]),
            Spatial_Embeddings(cfg, self.patch_sizes[1], image_size=image_size//2, input_channels=channel_list[1]),
            Spatial_Embeddings(cfg, self.patch_sizes[2], image_size=image_size//4, input_channels=channel_list[2]),
            Spatial_Embeddings(cfg, self.patch_sizes[3], image_size=image_size//8, input_channels=channel_list[3]),
        ])

        #  Transformer Encoder 
        self.encoder = Encoder(cfg, channel_list)

        #  Initialize Linear Layers 
        self.apply(self._weight_init)

    def _weight_init(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.normal_(module.bias, std=1e-6)

    def forward(self, x1, x2, x3, x4):
        # Patch Embedding 
        embeddings = [
            embed(inp) for embed, inp in zip(self.embed_modules, (x1, x2, x3, x4))
        ]

        #  Encoder
        out1, out2, out3, out4 = self.encoder(*embeddings)

        return out1, out2, out3, out4


