import torch.nn as nn
import torch
import numpy as np
from .DAT import DAT
import torchvision.models as models

class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)

class Reconstruct(nn.Module):
    def __init__(self, in_ch, out_ch, k_size, up_scale):
        super().__init__()

        pad = 1 if k_size == 3 else 0

        self.proj = nn.Conv2d(
            in_channels=in_ch,
            out_channels=out_ch,
            kernel_size=k_size,
            padding=pad
        )

        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.up_scale = up_scale

    def forward(self, tokens):
        # tokens: (B, N, C)
        B, N, C = tokens.size()

        side = int(np.sqrt(N))  # h = w = sqrt(n_patch)

        feat = tokens.permute(0, 2, 1).contiguous()
        feat = feat.view(B, C, side, side)

        if self.up_scale[0] > 1:
            feat = nn.Upsample(scale_factor=self.up_scale)(feat)

        feat = self.proj(feat)
        feat = self.bn(feat)
        feat = self.relu(feat)

        return feat


class Down_block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.pool(x)
        x = self.block(x)
        return x


class DRA_C(nn.Module):
    """ Channel-wise DRA Module"""
    def __init__(self, skip_dim, decoder_dim, img_size, config):
        super().__init__()
        self.patch_size = img_size // 14
        self.ft_size = img_size
        self.patch_embeddings = nn.Conv2d(in_channels=decoder_dim,
                                       out_channels=decoder_dim,
                                       kernel_size=self.patch_size,
                                       stride=self.patch_size)
        self.conv = nn.Sequential(
            nn.Conv2d(decoder_dim, skip_dim, kernel_size=(1,1), bias=True),
            nn.BatchNorm2d(skip_dim),
            nn.ReLU(inplace=True))
        self.query = nn.Linear(decoder_dim, skip_dim, bias=False)
        self.key =   nn.Linear(config.transformer.embedding_channels, skip_dim, bias=False)
        self.value = nn.Linear(config.transformer.embedding_channels, skip_dim, bias=False)
        self.out = nn.Linear(skip_dim, skip_dim, bias=False)
        self.softmax = nn.Softmax(dim=-1)
        self.psi = nn.InstanceNorm2d(1)
        self.relu = nn.ReLU(inplace=True)
        self.reconstruct = Reconstruct(skip_dim, skip_dim, k_size=1,up_scale=(self.patch_size,self.patch_size))

    def forward(self, decoder, trans):
        decoder_mask = self.conv(decoder)
        decoder_L = self.patch_embeddings(decoder).flatten(2).transpose(-1, -2)
        query = self.query(decoder_L).transpose(-1, -2)
        key = self.key(trans)
        value = self.value(trans).transpose(-1, -2)
        ch_similarity_matrix = torch.matmul(query, key)
        ch_similarity_matrix = self.softmax(self.psi(ch_similarity_matrix.unsqueeze(1)).squeeze(1))
        out = torch.matmul(ch_similarity_matrix, value).transpose(-1, -2)
        out = self.out(out)
        out =  self.reconstruct(out)
        out = out * decoder_mask
        return out



class Up_Block(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels, image_size, cfg):
        super().__init__()

        self.scale = (image_size // 14, image_size // 14)

        self.upsampler = nn.Sequential(
            nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2),
            nn.BatchNorm2d(in_channels // 2),
            nn.ReLU(inplace=True)
        )

        # Dual Recalibration Attention (Channel-wise)
        self.attn = DRA_C(skip_channels, in_channels // 2, image_size, cfg)

        self.merge_conv = nn.Sequential(
            nn.Conv2d(in_channels // 2 + skip_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, dec_feat, skip_feat):
        up_feat = self.upsampler(dec_feat)
        refined_skip = self.attn(up_feat, skip_feat)

        fused = torch.cat([refined_skip, up_feat], dim=1)
        out = self.merge_conv(fused)

        return out


class UDTransNet(nn.Module):
    def __init__(self, cfg, in_channels=3, num_classes=1, image_size=224):
        super().__init__()

        self.num_classes = num_classes

        backbone = models.resnet34(pretrained=True)

        enc_filters = [64, 64, 128, 256, 512]
        dec_filters = cfg.decoder_channels

        # Encoder (ResNet Stem + Blocks)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, enc_filters[0], kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(enc_filters[0]),
            nn.ReLU(inplace=True),

            nn.Conv2d(enc_filters[0], enc_filters[0], kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(enc_filters[0]),
            nn.ReLU(inplace=True),
        )

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.stage1 = backbone.layer1
        self.stage2 = backbone.layer2
        self.stage3 = backbone.layer3
        self.stage4 = backbone.layer4

        # DAT Transformer Module
        self.dat_module = DAT(
            cfg,
            image_size,
            channel_list=enc_filters[0:4],
            patch_sizes=cfg.patch_sizes
        )

        # Decoder with DRA Blocks
        self.up_stage5 = Up_Block(enc_filters[4],  enc_filters[3], dec_filters[3], 28,  cfg)
        self.up_stage4 = Up_Block(dec_filters[3], enc_filters[2], dec_filters[2], 56,  cfg)
        self.up_stage3 = Up_Block(dec_filters[2], enc_filters[1], dec_filters[1], 112, cfg)
        self.up_stage2 = Up_Block(dec_filters[1], enc_filters[0], dec_filters[0], 224, cfg)

        # Prediction Head
        self.classifier = nn.Sequential(
            nn.Conv2d(dec_filters[0], dec_filters[0] // 2, kernel_size=1),
            nn.BatchNorm2d(dec_filters[0] // 2),
            nn.ReLU(inplace=True),

            nn.Conv2d(dec_filters[0] // 2, num_classes, kernel_size=1),
        )

        self.out_activation = nn.Sigmoid()

    def forward(self, x):
        # Encoder 
        feat1 = self.stem(x)
        feat1_pool = self.pool(feat1)

        feat2 = self.stage1(feat1_pool)
        feat3 = self.stage2(feat2)
        feat4 = self.stage3(feat3)
        feat5 = self.stage4(feat4)

        # DAT Transformer 
        t1, t2, t3, t4 = self.dat_module(feat1, feat2, feat3, feat4)

        # Decoder 
        d4 = self.up_stage5(feat5, t4)
        d3 = self.up_stage4(d4,   t3)
        d2 = self.up_stage3(d3,   t2)
        d1 = self.up_stage2(d2,   t1)

        # Output 
        logits = self.classifier(d1)

        return self.out_activation(logits)
        






