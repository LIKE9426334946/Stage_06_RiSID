"""基于 MSBANet 的语义分割网络。原文 https://doi.org/10.1038/s41598-025-33943-2"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18


class ResNet18Encoder(nn.Module):
    """返回 1/4、1/8、1/16、1/32 四级特征，接受项目数据集的 [0, 1] 图像。"""

    def __init__(self, in_channels: int, pretrained: bool):
        super().__init__()
        backbone = resnet18(weights=None)
        if in_channels == 3:
            mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        else:
            # 非 RGB 输入按调用者的尺度使用，首层按通道平均后分配预训练权重。
            mean, std = [0.0] * in_channels, [1.0] * in_channels
            conv = nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False)
            if pretrained:
                with torch.no_grad():
                    conv.weight.copy_(backbone.conv1.weight.sum(1, keepdim=True) / in_channels)
            backbone.conv1 = conv
        self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, -1, 1, 1), persistent=False)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1, self.layer2 = backbone.layer1, backbone.layer2
        self.layer3, self.layer4 = backbone.layer3, backbone.layer4

    def forward(self, image: Tensor):
        x = self.stem((image - self.mean) / self.std)
        c1 = self.layer1(x)  # [B,  64, H/4,  W/4]
        c2 = self.layer2(c1)  # [B, 128, H/8,  W/8]
        c3 = self.layer3(c2)  # [B, 256, H/16, W/16]
        c4 = self.layer4(c3)  # [B, 512, H/32, W/32]
        return c1, c2, c3, c4


class MultiScaleMHSA(nn.Module):
    """MSBANet 的多尺度注意力。Q 保留空间网格，K、V 来自池化后的多尺度上下文。"""

    def __init__(self, channels, heads, dilations):
        super().__init__()
        self.heads = heads
        self.head_dim = channels // heads
        reduced = channels // 4
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels, 1),
            nn.Conv2d(channels, reduced, 1),
            nn.ReLU6(),
            nn.Conv2d(reduced, channels, 1),
            nn.Sigmoid(),
        )
        self.reduce = nn.Conv2d(channels, reduced, 1)
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(reduced, reduced, 3, dilation=d, padding=d, groups=reduced),
                    nn.Conv2d(reduced, channels, 1),
                )
                for d in dilations
            ]
        )
        self.mix = nn.Conv2d(channels, channels, 1)
        self.context_pool = nn.AdaptiveAvgPool2d((8, 8))
        self.q_proj = nn.Conv2d(channels, channels, 1)
        self.k_proj = nn.Conv2d(channels, channels, 1)
        self.v_proj = nn.Conv2d(channels, channels, 1)
        self.out_proj = nn.Conv2d(channels, channels, 1)

    def split_heads(self, x):
        return x.reshape(x.shape[0], self.heads, self.head_dim, -1).transpose(-2, -1)

    def forward(self, x):
        reduced = self.reduce(x)
        m1, m2, m3 = (branch(reduced) for branch in self.branches)
        context = self.context_pool(x * self.mix(m1 + m2 + m3))
        q = self.split_heads(self.q_proj(x))  # [B, heads, h*w, d]
        k = self.split_heads(self.k_proj(context))  # [B, heads, 64, d]
        v = self.split_heads(self.v_proj(context))
        scores = (q @ k.transpose(-2, -1)) * self.head_dim**-0.5
        attended = scores.softmax(dim=-1) @ v
        merged = attended.transpose(-2, -1).reshape_as(x)
        return self.out_proj(merged) + x * self.channel_gate(x)


class DynamicMConvGLU(nn.Module):
    """逐像素预测 3 个 softmax 权重，在 3×3、5×5、7×7 感受野间选择。"""

    def __init__(self, channels):
        super().__init__()
        self.gate_proj = nn.Conv2d(channels, channels, 1)
        self.value_proj = nn.Conv2d(channels, channels, 1)
        self.dw3 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.dw5 = nn.Conv2d(channels, channels, 5, padding=2, groups=channels)
        self.dw7 = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.scale_weights = nn.Conv2d(3 * channels, 3, 1)
        self.out_proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        u = self.gate_proj(x)
        f3, f5, f7 = self.dw3(u), self.dw5(u), self.dw7(u)
        weights = self.scale_weights(torch.cat((f3, f5, f7), dim=1)).softmax(dim=1)
        w3, w5, w7 = weights.split(1, dim=1)  # 各 [B, 1, h, w]
        gate = F.gelu(w3 * f3 + w5 * f5 + w7 * f7)
        return x + self.out_proj(gate * self.value_proj(x))


class MSTB(nn.Module):
    def __init__(self, channels, heads, dilations):
        super().__init__()
        self.mhsa = MultiScaleMHSA(channels, heads, dilations)
        self.bn1 = nn.BatchNorm2d(channels)
        self.glu = DynamicMConvGLU(channels)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        x = x + self.bn1(self.mhsa(x))
        return x + self.bn2(self.glu(x))


class DifferenceGuidedFusion(nn.Module):
    """用深、浅特征及其差异学习空间门控，控制浅层信息进入解码器的比例。"""

    def __init__(self, channels):
        super().__init__()
        self.deep_proj = nn.Conv2d(channels, channels, 1)
        self.skip_proj = nn.Conv2d(channels, channels, 1)
        self.gate = nn.Conv2d(3 * channels, 1, 1)
        self.fusion = nn.Conv2d(2 * channels, channels, 1)

    def forward(self, deep, skip):
        deep = F.interpolate(deep, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        deep, skip = self.deep_proj(deep), self.skip_proj(skip)
        diff = (F.normalize(deep, dim=1, eps=1e-6) - F.normalize(skip, dim=1, eps=1e-6)).abs()
        weight = torch.sigmoid(self.gate(torch.cat((deep, skip, diff), dim=1)))
        return self.fusion(torch.cat((deep, weight * skip), dim=1))


class UncertaintyBoundaryHead(nn.Module):
    """粗分割熵与学习到的边缘权重共同控制局部残差修正。"""

    def __init__(self, channels, out_channels):
        super().__init__()
        self.out_channels = out_channels
        self.max_entropy = math.log(2 if out_channels == 1 else out_channels)
        self.classifier = nn.Conv2d(channels, out_channels, 1)
        edge_channels = max(8, channels // 4)
        self.edge = nn.Sequential(
            nn.Conv2d(channels, edge_channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(edge_channels, 1, 1),
        )
        self.refine = nn.Conv2d(channels, channels, 3, padding=1)

    def uncertainty(self, logits):
        # 在 FP32 中计算，logsigmoid / log_softmax 可处理接近 0 或 1 的概率。
        z = logits.float()
        if self.out_channels == 1:
            p = z.sigmoid()
            entropy = -(p * F.logsigmoid(z) + (1 - p) * F.logsigmoid(-z))
        else:
            log_p = z.log_softmax(dim=1)
            entropy = -(log_p.exp() * log_p).sum(dim=1, keepdim=True)
        return (entropy / self.max_entropy).clamp(0, 1).to(logits.dtype)

    def forward(self, x):
        coarse_logits = self.classifier(x)
        edge_logits = self.edge(x)  # [B, 1, h, w]
        attention = self.uncertainty(coarse_logits) * edge_logits.sigmoid()
        refined = x + attention * self.refine(x)
        return self.classifier(refined)  # 粗、细两次分类共享权重


class BaseModel_03(nn.Module):
    """ResNet-18 四级编码 + 四级 MSTB + 三级差异引导融合 + 边缘细化。"""

    def __init__(self, in_channels=3, out_channels=1, *, pretrained=True, decoder_channels=128, heads=4):
        super().__init__()
        if min(in_channels, out_channels, heads) < 1 or decoder_channels < 4:
            raise ValueError("输入、输出、头数须为正数，解码宽度须至少为 4")
        if decoder_channels % heads:
            raise ValueError("decoder_channels 需要能被 heads 整除")
        self.encoder = ResNet18Encoder(in_channels, pretrained)
        c = decoder_channels
        self.projections = nn.ModuleList(nn.Conv2d(width, c, 1) for width in (64, 128, 256, 512))
        self.mstb4 = MSTB(c, heads, (1, 3, 5))
        self.fuse3 = DifferenceGuidedFusion(c)
        self.mstb3 = MSTB(c, heads, (3, 5, 7))
        self.fuse2 = DifferenceGuidedFusion(c)
        self.mstb2 = MSTB(c, heads, (5, 7, 9))
        self.fuse1 = DifferenceGuidedFusion(c)
        self.mstb1 = MSTB(c, heads, (7, 9, 11))
        self.head = UncertaintyBoundaryHead(c, out_channels)

    def forward(self, image: Tensor) -> Tensor:
        features = self.encoder(image)
        p1, p2, p3, p4 = (proj(feat) for proj, feat in zip(self.projections, features))
        d4 = self.mstb4(p4)  # H/32
        d3 = self.mstb3(self.fuse3(d4, p3))  # H/16
        d2 = self.mstb2(self.fuse2(d3, p2))  # H/8
        d1 = self.mstb1(self.fuse1(d2, p1))  # H/4
        logits = self.head(d1)
        # 输出与原图同尺寸的原始分数 [B, out_channels, H, W]。
        return F.interpolate(logits, size=image.shape[-2:], mode="bilinear", align_corners=False)
