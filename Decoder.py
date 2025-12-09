import torch
import torch.nn as nn
import torch.nn.functional as F

class LightDecoder(nn.Module):
    """轻量级解码路径 - 用于简单区域"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        # 使用深度可分离卷积减少参数量
        self.depthwise = nn.Conv2d(in_channels, in_channels,
                                   kernel_size=3, padding=1,
                                   groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels,
                                   kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class HeavyDecoder(nn.Module):
    """重量级解码路径 - 用于复杂区域"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        mid_channels = in_channels // 2

        # 多尺度特征提取
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True)
        )

        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True)
        )

        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, 3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True)
        )

        # 融合层
        self.fusion = nn.Sequential(
            nn.Conv2d(mid_channels * 3, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        x = torch.cat([x1, x2, x3], dim=1)
        x = self.fusion(x)
        return x

class ComplexityEstimator(nn.Module):
    """复杂度估计器 - 评估特征的复杂程度"""

    def __init__(self, in_channels):
        super().__init__()
        # 使用多个指标评估复杂度
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.gmp = nn.AdaptiveMaxPool2d(1)

        # 计算特征方差（复杂度指标）
        self.variance_estimator = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 4, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 全局平均池化和最大池化
        avg_pool = self.gap(x)
        max_pool = self.gmp(x)

        # 拼接并估计复杂度
        pooled = torch.cat([avg_pool, max_pool], dim=1)
        complexity = self.variance_estimator(pooled)

        return complexity

class DynamicRouter(nn.Module):
    """动态路由器 - 根据特征复杂度分配路径权重"""

    def __init__(self, in_channels, temperature=1.0):
        super().__init__()
        self.temperature = temperature

        # 复杂度估计
        self.complexity_estimator = ComplexityEstimator(in_channels)

        # 路由决策网络
        self.router = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 4, 2, 1)  # 2个路径
        )

    def forward(self, x, hard=False):
        # 获取复杂度分数
        complexity = self.complexity_estimator(x)

        # 计算路由权重
        route_logits = self.router(x)  # [B, 2, 1, 1]

        if hard:
            # 硬路由：Gumbel-Softmax (推理时使用)
            route_weights = F.gumbel_softmax(route_logits, tau=self.temperature, hard=True, dim=1)
        else:
            # 软路由：标准Softmax (训练时使用)
            route_weights = F.softmax(route_logits / self.temperature, dim=1)

        return route_weights, complexity

class DynamicRoutingDecoder(nn.Module):
    """动态路由解码器主模块"""

    def __init__(self, in_channels=64, out_channels=64, temperature=1.0):
        super().__init__()

        # 两条解码路径
        self.light_path = LightDecoder(in_channels, out_channels)
        self.heavy_path = HeavyDecoder(in_channels, out_channels)

        # 动态路由器
        self.router = DynamicRouter(in_channels, temperature)

        # 残差连接
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

        # 最终融合层
        self.fusion = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, hard_routing=False):
        """
        Args:
            x: 输入特征 [B, C, H, W]
            hard_routing: 是否使用硬路由(推理时True，训练时False)

        Returns:
            output: 解码后的特征
            route_info: 路由信息字典，包含权重和复杂度
        """
        # 获取路由权重
        route_weights, complexity = self.router(x, hard=hard_routing)

        # 通过两条路径
        light_out = self.light_path(x)
        heavy_out = self.heavy_path(x)

        # 加权融合
        w_light = route_weights[:, 0:1, :, :]  # [B, 1, 1, 1]
        w_heavy = route_weights[:, 1:2, :, :]  # [B, 1, 1, 1]

        routed_out = w_light * light_out + w_heavy * heavy_out

        # 残差连接
        residual = self.shortcut(x)
        output = self.fusion(routed_out + residual)

        # 返回路由信息用于分析和损失计算
        route_info = {
            'weights': route_weights,
            'complexity': complexity,
            'light_ratio': w_light.mean().item(),
            'heavy_ratio': w_heavy.mean().item()
        }

        return output, route_info

class DynamicUpBlock(nn.Module):
    """动态路由上采样块"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dynamic_decoder = DynamicRoutingDecoder(in_channels, out_channels)

    def forward(self, x1, x2, hard_routing=False):
        """
        Args:
            x1: 低分辨率特征（需要上采样）
            x2: 高分辨率特征（跳跃连接）
            hard_routing: 是否使用硬路由
        """
        x1 = self.up(x1)

        # 处理尺寸不匹配
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])

        # 拼接特征
        x = torch.cat([x2, x1], dim=1)
        # 动态路由解码
        output, route_info = self.dynamic_decoder(x, hard_routing)

        return output, route_info

class MultiScaleDynamicDecoder2(nn.Module):
    """多尺度动态路由解码器 - 完整的上采样解码器"""

    def __init__(self, encoder_channels=None, decoder_channel=64, num_classes=6):
        super().__init__()
        # 动态路由上采样模块
        self.up1 = DynamicUpBlock(encoder_channels[0] + encoder_channels[1], decoder_channel)
        self.up2 = DynamicUpBlock(encoder_channels[2] + 64, decoder_channel)
        self.up3 = DynamicUpBlock(encoder_channels[3] + 64, decoder_channel)

        # 侧边输出（深度监督）
        self.side1 = nn.Conv2d(decoder_channel, num_classes, 1)
        self.side2 = nn.Conv2d(decoder_channel, num_classes, 1)
        self.side3 = nn.Conv2d(decoder_channel, num_classes, 1)

        # 最终输出头
        self.head = nn.Conv2d(decoder_channel, num_classes, 1)

        # 存储路由信息
        self.route_stats = []

    def forward(self, encoder_features, training=True):
        """
        Args:
            encoder_features: [x1, x2, x3, x4] 从浅到深的编码器特征
            training: 是否在训练模式
        """
        x1, x2, x3, x4 = encoder_features

        # 清空路由统计
        self.route_stats = []

        # 第一次上采样
        d3, route_info1 = self.up1(x4, x3, hard_routing=not training)
        self.route_stats.append(route_info1)
        side1 = F.interpolate(self.side1(d3), scale_factor=16,
                              mode='bilinear', align_corners=False)

        # 第二次上采样
        d2, route_info2 = self.up2(d3, x2, hard_routing=not training)
        self.route_stats.append(route_info2)
        side2 = F.interpolate(self.side2(d2), scale_factor=8,
                              mode='bilinear', align_corners=False)

        # 第三次上采样
        d1, route_info3 = self.up3(d2, x1, hard_routing=not training)
        self.route_stats.append(route_info3)
        side3 = F.interpolate(self.side3(d1), scale_factor=4,
                              mode='bilinear', align_corners=False)

        # 最终输出
        final_out = F.interpolate(self.head(d1), scale_factor=4,
                                  mode='bilinear', align_corners=False)

        if training:
            return final_out, side1, side2, side3
        else:
            return final_out


