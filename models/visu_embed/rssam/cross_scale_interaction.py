"""Cross-scale interaction on the four RemoteSAM feature maps."""

import torch
from torch import nn
from torch.nn import functional as F


class LinearBN(nn.Sequential):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.add_module("c", nn.Linear(in_features, out_features, bias=False))
        self.add_module("bn", nn.BatchNorm1d(out_features))

    def forward(self, x):
        x = self.c(x)
        return self.bn(x.flatten(0, 1)).reshape_as(x)


class Residual(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.m = module

    def forward(self, x):
        return x + self.m(x)


class ScaleAwareGate(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.local_embedding = nn.Conv2d(dim, dim, 1)
        self.bn1 = nn.BatchNorm2d(dim)
        self.global_embedding = nn.Conv2d(dim, dim, 1)
        self.bn2 = nn.BatchNorm2d(dim)
        self.global_act = nn.Conv2d(dim, dim, 1)
        self.bn3 = nn.BatchNorm2d(dim)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, local, pooled):
        size = local.shape[-2:]
        local_feat = self.bn1(self.local_embedding(local))
        global_feat = self.bn2(self.global_embedding(pooled))
        global_feat = F.interpolate(global_feat, size, mode="bilinear", align_corners=False)
        gate = self.act(self.bn3(self.global_act(pooled)) + 3) / 6
        gate = F.interpolate(gate, size, mode="bilinear", align_corners=False)
        return local_feat * gate + global_feat


class Attention(nn.Module):
    """Attend over three resolutions, then combine them on the finest grid."""

    def __init__(self, dim, key_dim=32, num_heads=8, attn_ratio=2):
        super().__init__()
        self.num_heads = num_heads
        self.scale = key_dim**-0.5
        self.key_dim = key_dim
        self.d = int(attn_ratio * key_dim)
        self.dh = self.d * num_heads
        self.qkv = LinearBN(dim, self.dh + key_dim * num_heads * 2)
        self.parallel_conv = nn.Sequential(
            nn.Hardswish(),
            nn.Conv2d(self.dh, self.dh, kernel_size=3, padding=1, groups=self.dh),
        )
        self.to_out = nn.Linear(self.dh, dim)

    def forward(self, x, grids):
        batch, length, _ = x.shape
        lengths = [h * w for h, w in grids]
        qkv = self.qkv(x).view(batch, length, self.num_heads, -1)
        q, k, v = qkv.split([self.key_dim, self.key_dim, self.d], dim=3)
        q, k, v = (t.permute(0, 2, 1, 3) for t in (q, k, v))

        # Only the values on the finest grid enter the depthwise convolution.
        base = v[:, :, : lengths[0], :].permute(0, 1, 3, 2).contiguous()
        conv = self.parallel_conv(base.view(batch, self.dh, *grids[0])).flatten(2)

        attention = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        tokens = (attention @ v).transpose(1, 2).reshape(batch, length, self.dh)
        tokens = tokens.permute(0, 2, 1).contiguous()
        full, mid, small = tokens.split(lengths, dim=2)

        def upsample(values, shape):
            feature = values.view(batch, self.dh, *shape)
            return F.interpolate(feature, grids[0], mode="bilinear", align_corners=False).flatten(2)

        output = full + upsample(mid, grids[1]) + upsample(small, grids[2]) + conv
        return self.to_out(output.permute(0, 2, 1))


class CrossScaleAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(dim)
        self.DWConv1 = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, stride=2, padding=1, groups=dim),
            nn.BatchNorm2d(dim),
        )
        self.DWConv2 = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=5, stride=3, padding=2, groups=dim),
            nn.BatchNorm2d(dim),
        )
        self.attention = Attention(dim)
        self.bn4 = nn.BatchNorm2d(dim)
        self.activate = nn.Hardswish()
        self.conv = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        base = self.bn1(x)
        maps = (base, self.DWConv1(base), self.DWConv2(base))
        grids = [feature.shape[-2:] for feature in maps]
        tokens = torch.cat([feature.flatten(2) for feature in maps], dim=2).permute(0, 2, 1)
        attended = self.attention(tokens, grids)
        attended = attended.permute(0, 2, 1).contiguous().view_as(x)
        return self.conv(self.activate(self.bn4(attended)))


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(dim)
        self.conv1 = nn.Conv2d(dim, hidden_dim, 1)
        self.bn2 = nn.BatchNorm2d(hidden_dim)
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, groups=dim)
        self.relu = nn.ReLU6()
        self.conv3 = nn.Conv2d(hidden_dim, dim, 1)

    def forward(self, x):
        x = self.conv1(self.bn1(x))
        return self.conv3(self.relu(self.conv2(self.bn2(x))))


class IntraFeedForward(nn.Module):
    def __init__(self, channels, mlp_ratio=2):
        super().__init__()
        self.channels = [dim // 4 for dim in channels]
        for i, dim in enumerate(self.channels, 1):
            self.add_module(f"ff{i}", Residual(FeedForward(dim, mlp_ratio * dim)))

    def forward(self, x):
        parts = x.split(self.channels, dim=1)
        return torch.cat([getattr(self, f"ff{i}")(part) for i, part in enumerate(parts, 1)], dim=1)


class CIMBlock(nn.Module):
    def __init__(self, dim, channels, mlp_ratio=2):
        super().__init__()
        self.csa1 = Residual(CrossScaleAttention(dim))
        self.intra_ff = Residual(IntraFeedForward(channels, mlp_ratio))
        self.csa2 = Residual(CrossScaleAttention(dim))
        self.ff = Residual(FeedForward(dim, dim * mlp_ratio))

    def forward(self, x):
        return self.ff(self.csa2(self.intra_ff(self.csa1(x))))


class CIM(nn.Module):
    """Aggregate the pyramid at stride 32 and redistribute the pooled context."""

    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        dim = sum(channels)
        hidden_dim = dim // 4
        self.down_channel = nn.Conv2d(dim, hidden_dim, 1)
        self.up_channel = nn.Conv2d(hidden_dim, dim, 1)
        self.block = nn.ModuleList([CIMBlock(hidden_dim, channels)])
        self.bn = nn.BatchNorm2d(hidden_dim)
        self.fusion = nn.ModuleList([ScaleAwareGate(channel) for channel in channels])

    def forward(self, features):
        size = features[-1].shape[-2:]
        pooled = torch.cat([F.adaptive_avg_pool2d(feature, size) for feature in features], dim=1)
        x = self.block[0](self.down_channel(pooled))
        context = self.up_channel(self.bn(x)).split(self.channels, dim=1)
        return tuple(
            gate(local, global_) for gate, local, global_ in zip(self.fusion, features, context)
        )
