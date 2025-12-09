import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch_dct import dct_2d, idct_2d
from toolbox.backbone.DFormer.DFormer import DFormer_Tiny

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Up(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class FrequencyDecomposition(nn.Module):
    """
    频域分解模块：使用DCT分解为低频和高频分量

    动机：
    - RGB图像的纹理信息主要在高频
    - NDSM的结构信息主要在低频
    - 分频处理可以更好地利用各模态的优势

    使用torch-dct库进行高效的DCT变换
    """

    def __init__(self, channels, num_freq_bands=4):
        super().__init__()
        self.num_freq_bands = num_freq_bands

        # 学习频率重要性权重
        self.freq_importance = nn.Parameter(torch.ones(num_freq_bands))

    def dct2d(self, x):
        """
        2D DCT变换 (使用torch-dct库)
        Args:
            x: (B, C, H, W)
        Returns:
            x_dct: (B, C, H, W) DCT系数
        """

        B, C, H, W = x.shape
        # torch-dct的dct_2d对最后两个维度进行变换
        # 需要reshape以处理批量和通道
        x_reshaped = x.contiguous().view(B * C, H, W)
        x_dct = dct_2d(x_reshaped, norm='ortho')
        x_dct = x_dct.contiguous().view(B, C, H, W)

        return x_dct

    def idct2d(self, X):
        """
        2D IDCT逆变换 (使用torch-dct库)
        Args:
            X: (B, C, H, W) DCT系数
        Returns:
            x: (B, C, H, W) 空域信号
        """

        B, C, H, W = X.shape
        X_reshaped = X.view(B * C, H, W)
        x = idct_2d(X_reshaped, norm='ortho')
        x = x.view(B, C, H, W)

        return x

    def forward(self, x):
        """
        将输入分解为多个频带
        Args:
            x: (B, C, H, W)
        Returns:
            low_freq: 低频分量（结构信息）
            high_freq: 高频分量（纹理信息）
            x_freq: 完整的DCT系数
        """
        B, C, H, W = x.shape

        # DCT变换
        x_freq = self.dct2d(x)

        # 计算频率半径矩阵
        # DCT系数：(0,0)是DC分量（最低频），远离原点频率越高
        freq_h = torch.arange(H, device=x.device, dtype=torch.float32).view(-1, 1)
        freq_w = torch.arange(W, device=x.device, dtype=torch.float32).view(1, -1)
        freq_radius = torch.sqrt(freq_h ** 2 + freq_w ** 2)
        max_radius = math.sqrt(H ** 2 + W ** 2)

        # 归一化频率半径到[0, 1]
        freq_radius_norm = freq_radius / max_radius

        # 定义低频和高频的阈值（可以设为可学习参数）
        low_freq_threshold = 0.3  # 30%的频率范围为低频

        # 创建频率掩码
        low_freq_mask = (freq_radius_norm < low_freq_threshold).float()
        high_freq_mask = 1.0 - low_freq_mask

        # 将掩码扩展到batch和channel维度
        low_freq_mask = low_freq_mask.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
        high_freq_mask = high_freq_mask.unsqueeze(0).unsqueeze(0)

        # 分离低频和高频分量
        low_freq_component = x_freq * low_freq_mask
        high_freq_component = x_freq * high_freq_mask

        # 逆DCT变换回空域
        low_freq = self.idct2d(low_freq_component)
        high_freq = self.idct2d(high_freq_component)

        return low_freq, high_freq, x_freq


class UncertaintyEstimator(nn.Module):
    """
    不确定性估计模块：估计特征的预测置信度

    动机：
    - 不同区域、不同模态的可靠性不同
    - 显式建模不确定性，动态调整融合权重
    - 提供可解释的融合依据
    """

    def __init__(self, in_channels):
        super().__init__()

        # 认知不确定性估计（通过特征方差）
        self.uncertainty_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 4, 1),
            nn.BatchNorm2d(in_channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 4, 1, 1),
            nn.Sigmoid()  # 输出0-1之间的不确定性
        )

        # 特征统计量计算
        self.feature_stats = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 2, in_channels, 1)
        )

    def forward(self, x):
        """
        Args:
            x: 输入特征 (B, C, H, W)
        Returns:
            uncertainty: 不确定性图 (B, 1, H, W)，值越大表示越不确定
            confidence: 置信度图 (B, 1, H, W)，值越大表示越可信
        """
        # 计算局部不确定性
        uncertainty = self.uncertainty_head(x)

        # 计算全局特征统计
        global_stats = self.feature_stats(x)

        # 特征一致性：局部特征与全局统计的差异
        local_global_diff = torch.abs(x - global_stats).mean(dim=1, keepdim=True)
        local_global_diff = torch.sigmoid(local_global_diff)

        # 综合不确定性
        uncertainty = uncertainty * 0.7 + local_global_diff * 0.3
        confidence = 1.0 - uncertainty

        return uncertainty, confidence


class FrequencyAwareUncertaintyFusion(nn.Module):
    """
    频域感知的不确定性引导融合模块

    核心创新：
    1. 频域分解：RGB提供高频纹理，NDSM提供低频结构
    2. 双路不确定性：分别估计频域和空域的置信度
    3. 自适应融合：根据不确定性动态调整融合策略
    """

    def __init__(self, dim_rgb, dim_ndsm, dim_inter=64):
        super().__init__()

        # ===== 1. 模态对齐 =====
        self.ndsm_proj = nn.Sequential(
            nn.Conv2d(dim_ndsm, dim_inter, 1, bias=False),
            nn.BatchNorm2d(dim_inter)
        )

        self.rgb_proj = nn.Sequential(
            nn.Conv2d(dim_rgb, dim_inter, 1, bias=False),
            nn.BatchNorm2d(dim_inter)
        )

        # ===== 2. 频域分解 =====
        self.freq_decomp_rgb = FrequencyDecomposition(dim_inter)
        self.freq_decomp_ndsm = FrequencyDecomposition(dim_inter)

        # ===== 3. 低频结构融合（NDSM主导）=====
        self.low_freq_fusion = nn.Sequential(
            nn.Conv2d(dim_inter * 2, dim_inter, 3, padding=1, bias=False),
            nn.BatchNorm2d(dim_inter),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim_inter, dim_inter, 3, padding=1, bias=False),
            nn.BatchNorm2d(dim_inter)
        )

        # ===== 4. 高频纹理融合（RGB主导）=====
        self.high_freq_fusion = nn.Sequential(
            nn.Conv2d(dim_inter * 2, dim_inter, 3, padding=1, bias=False),
            nn.BatchNorm2d(dim_inter),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim_inter, dim_inter, 3, padding=1, bias=False),
            nn.BatchNorm2d(dim_inter)
        )

        # ===== 5. 不确定性估计 =====
        self.uncertainty_rgb = UncertaintyEstimator(dim_inter)
        self.uncertainty_ndsm = UncertaintyEstimator(dim_inter)

        # 频域不确定性估计
        self.freq_uncertainty = nn.Sequential(
            nn.Conv2d(dim_inter * 2, dim_inter // 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim_inter // 2, 2, 1),  # 2通道：低频和高频的不确定性
            nn.Sigmoid()
        )

        # ===== 6. 自适应融合门控 =====
        self.adaptive_gate = nn.Sequential(
            nn.Conv2d(dim_inter * 2 + 4, dim_inter, 1),  # +4: 两个模态的不确定性(2) + 频域不确定性(2)
            nn.ReLU(inplace=True),
            nn.Conv2d(dim_inter, dim_inter, 1),
            nn.Sigmoid()
        )

        # 频域重组权重
        self.freq_reweight = nn.Sequential(
            nn.Conv2d(dim_inter * 2, dim_inter, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim_inter, 2, 1),  # 2通道：低频和高频的权重
            nn.Softmax(dim=1)
        )

    def forward(self, feat_rgb, feat_ndsm):
        """
        Args:
            feat_rgb: RGB特征 (B, C_rgb, H, W)
            feat_ndsm: NDSM特征 (B, C_ndsm, H, W)
        Returns:
            fused: 融合特征 (B, C_rgb, H, W)
            uncertainty_map: 融合后的不确定性图（用于可视化）
            freq_weights: 频域权重（用于分析）
        """
        B, C, H, W = feat_rgb.shape

        # ===== Step 1: NDSM投影 =====
        feat_ndsm_proj = self.ndsm_proj(feat_ndsm)
        feat_rgb_proj = self.rgb_proj(feat_rgb)

        # ===== Step 2: 频域分解 =====
        rgb_low, rgb_high, _ = self.freq_decomp_rgb(feat_rgb_proj)
        ndsm_low, ndsm_high, _ = self.freq_decomp_ndsm(feat_ndsm_proj)

        # ===== Step 3: 分频融合 =====
        # 低频融合（结构信息，NDSM权重更大）
        low_combined = torch.cat([rgb_low, ndsm_low], dim=1)
        low_fused = self.low_freq_fusion(low_combined)

        # 高频融合（纹理信息，RGB权重更大）
        high_combined = torch.cat([rgb_high, ndsm_high], dim=1)
        high_fused = self.high_freq_fusion(high_combined)

        # ===== Step 4: 不确定性估计 =====
        # 空域不确定性
        unc_rgb, conf_rgb = self.uncertainty_rgb(feat_rgb_proj)
        unc_ndsm, conf_ndsm = self.uncertainty_ndsm(feat_ndsm_proj)

        # 频域不确定性
        freq_combined = torch.cat([low_fused, high_fused], dim=1)
        freq_unc = self.freq_uncertainty(freq_combined)  # (B, 2, H, W)
        freq_unc_low = freq_unc[:, 0:1, :, :]
        freq_unc_high = freq_unc[:, 1:2, :, :]

        # ===== Step 5: 频域自适应重组 =====
        # 根据频域不确定性动态调整低频和高频的权重
        freq_weights = self.freq_reweight(freq_combined)  # (B, 2, H, W)
        w_low = freq_weights[:, 0:1, :, :] * (1 - freq_unc_low)  # 不确定性越低，权重越高
        w_high = freq_weights[:, 1:2, :, :] * (1 - freq_unc_high)

        # 重组频域特征
        freq_reconstructed = w_low * low_fused + w_high * high_fused

        # ===== Step 6: 空域自适应融合 =====
        # 构建门控输入：原始特征 + 频域重组特征 + 所有不确定性
        gate_input = torch.cat([
            feat_rgb_proj,
            freq_reconstructed,
            conf_rgb,  # RGB置信度
            conf_ndsm,  # NDSM置信度
            1 - freq_unc_low,  # 低频置信度
            1 - freq_unc_high  # 高频置信度
        ], dim=1)

        adaptive_weight = self.adaptive_gate(gate_input)

        # 最终融合：置信度加权
        # RGB和频域重组的加权组合
        fused = feat_rgb_proj * conf_rgb + freq_reconstructed * adaptive_weight * conf_ndsm
        fused = fused / (conf_rgb + adaptive_weight * conf_ndsm + 1e-6)

        # ===== 输出不确定性图（用于可视化和loss）=====
        # 综合不确定性：考虑空域和频域
        final_uncertainty = (unc_rgb + unc_ndsm) / 2.0 * (freq_unc_low + freq_unc_high) / 2.0

        return fused, final_uncertainty, freq_weights


class MultiScaleFreqUncertaintyFusion(nn.Module):
    """
    多尺度频域-不确定性融合模块
    整合所有层级的融合
    """

    def __init__(self, dims_rgb, dims_ndsm):
        super().__init__()
        self.num_levels = len(dims_rgb)

        # 为每一层创建融合模块
        self.fusion_modules = nn.ModuleList([
            FrequencyAwareUncertaintyFusion(dim_r, dim_n)
            for dim_r, dim_n in zip(dims_rgb, dims_ndsm)
        ])

        # 跨层不确定性传播
        self.uncertainty_propagation = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(2, 1, 1),  # 融合当前层和上一层的不确定性
                nn.Sigmoid()
            ) for _ in range(self.num_levels - 1)
        ])

    def forward(self, feats_rgb, feats_ndsm):
        """
        Args:
            feats_rgb: List[Tensor], RGB多尺度特征
            feats_ndsm: List[Tensor], NDSM多尺度特征
        Returns:
            fused_feats: List[Tensor], 融合后的特征
            uncertainty_maps: List[Tensor], 各层不确定性图
            freq_weights_list: List[Tensor], 各层频域权重
        """
        fused_feats = []
        uncertainty_maps = []
        freq_weights_list = []

        prev_uncertainty = None

        for i in range(self.num_levels):
            # 当前层融合
            fused, uncertainty, freq_weights = self.fusion_modules[i](
                feats_rgb[i], feats_ndsm[i]
            )

            # 跨层不确定性传播（高层的不确定性指导低层）
            if i > 0 and prev_uncertainty is not None:
                # 上采样上一层的不确定性
                prev_unc_upsampled = F.interpolate(
                    prev_uncertainty,
                    size=uncertainty.shape[2:],
                    mode='bilinear',
                    align_corners=True
                )
                # 融合当前层和上一层的不确定性
                combined_unc = torch.cat([uncertainty, prev_unc_upsampled], dim=1)
                uncertainty = self.uncertainty_propagation[i - 1](combined_unc)

            fused_feats.append(fused)
            uncertainty_maps.append(uncertainty)
            freq_weights_list.append(freq_weights)

            prev_uncertainty = uncertainty

        return fused_feats, uncertainty_maps, freq_weights_list


class UncertaintyAwareLoss(nn.Module):
    """
    不确定性感知损失函数

    创新点：
    - 高不确定性区域给予更小的惩罚权重
    - 鼓励模型在确定区域给出准确预测
    - 防止模型过度自信
    """

    def __init__(self, num_classes=6):
        super().__init__()
        self.ce_loss = nn.CrossEntropyLoss(reduction='none')

    def forward(self, pred, target, uncertainty_map):
        """
        Args:
            pred: 预测 (B, num_classes, H, W)
            target: 标签 (B, H, W)
            uncertainty_map: 不确定性图 (B, 1, H, W)
        """
        # 基础交叉熵损失
        ce = self.ce_loss(pred, target)  # (B, H, W)

        # 置信度加权：不确定性高的区域权重小
        confidence = 1.0 - uncertainty_map.squeeze(1)
        weighted_ce = ce * confidence

        # 不确定性正则：鼓励模型降低不确定性
        uncertainty_reg = uncertainty_map.mean()

        total_loss = weighted_ce.mean() + 0.1 * uncertainty_reg

        return total_loss


# ===== 完整模型 =====
class DFormer_T_FreqUncertainty(nn.Module):
    """
    频域-不确定性引导的DFormer

    核心贡献：
    1. 频域分解：分别建模低频结构和高频纹理
    2. 双路不确定性：空域和频域同时估计置信度
    3. 自适应融合：动态调整RGB和NDSM的贡献
    """

    def __init__(self, num_classes=6, pretrained=True):
        super().__init__()

        self.encoder = DFormer_Tiny(pretrained=pretrained)
        self.dims_rgb = [32, 64, 128, 256]
        self.dims_ndsm = [16, 32, 64, 128]

        # 核心融合模块
        self.fusion = MultiScaleFreqUncertaintyFusion(
            self.dims_rgb, self.dims_ndsm
        )


        # ===== 解码器 =====
        self.up1 = Up(128, 64)
        self.up2 = Up(128, 64)
        self.up3 = Up(128, 64)

        # ===== 输出头 =====
        self.side1 = nn.Conv2d(64, num_classes, kernel_size=1)
        self.side2 = nn.Conv2d(64, num_classes, kernel_size=1)
        self.head = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, rgb, ndsm):
        """
        Args:
            rgb: RGB图像 (B, 3, H, W)
            ndsm: NDSM图像 (B, 3, H, W)
        Returns:
            outputs: List[预测图]
            uncertainty_maps: List[不确定性图]
            freq_weights: List[频域权重]
        """
        # 编码
        feats_rgb, feats_ndsm = self.encoder(rgb, ndsm)

        # 频域-不确定性融合
        fused_feats, uncertainty_maps, freq_weights = self.fusion(
            feats_rgb, feats_ndsm
        )

        # 解码
        x = self.up1(fused_feats[3], fused_feats[2])
        out1 = F.interpolate(self.side1(x), scale_factor=16, mode='bilinear', align_corners=True)

        x = self.up2(x, fused_feats[1])
        out2 = F.interpolate(self.side2(x), scale_factor=8, mode='bilinear', align_corners=True)

        x = self.up3(x, fused_feats[0])
        out3 = F.interpolate(self.head(x), scale_factor=4, mode='bilinear', align_corners=True)

        outputs = [out1, out2, out3]

        return outputs, uncertainty_maps, freq_weights

# 6.38M
# ===== 测试代码 =====
if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    B, H, W = 2, 256, 256

    rgb = torch.randn(B, 3, H, W).to(device)
    ndsm = torch.randn(B, 3, H, W).to(device)

    print("=" * 80)
    print("频域-不确定性融合网络测试 (使用torch-dct)")
    print("=" * 80)

    # 测试频域分解模块
    print("\n[1] 测试频域分解模块...")
    freq_decomp = FrequencyDecomposition(channels=64).to(device)
    test_feat = torch.randn(B, 64, 64, 64).to(device)
    low, high, freq = freq_decomp(test_feat)
    print(f"  输入: {test_feat.shape}")
    print(f"  低频分量: {low.shape}, 能量: {low.abs().mean():.4f}")
    print(f"  高频分量: {high.shape}, 能量: {high.abs().mean():.4f}")
    print(f"  重构误差: {(test_feat - (low + high)).abs().mean():.6f}")

    # 测试完整模型
    print("\n[2] 测试完整模型...")
    model = DFormer_T_FreqUncertainty(num_classes=6).to(device)

    outputs, uncertainty_maps, freq_weights = model(rgb, ndsm)

    params = sum(p.numel() for p in model.parameters()) / 1e6

    print(f"\n模型参数量: {params:.2f}M")
    print(f"\n输出形状:")
    for i, out in enumerate(outputs):
        print(f"  输出{i + 1}: {out.shape}")

    print(f"\n不确定性图:")
    for i, unc in enumerate(uncertainty_maps):
        print(f"  层{i + 1}: {unc.shape}, 范围: [{unc.min():.3f}, {unc.max():.3f}]")

    print(f"\n频域权重:")
    for i, fw in enumerate(freq_weights):
        print(f"  层{i + 1}: {fw.shape}")
        print(f"    低频权重均值: {fw[:, 0].mean():.3f}")
        print(f"    高频权重均值: {fw[:, 1].mean():.3f}")
