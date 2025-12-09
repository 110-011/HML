import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class BasicConv2d(nn.Module):
    """基础卷积块"""

    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return x


class RotatedConv2d(nn.Module):
    """可旋转卷积 - 通过旋转输入特征图实现方向敏感"""

    def __init__(self, in_channels, out_channels, kernel_size, angle, stride=1, padding=0, dilation=1):
        super().__init__()
        self.angle = angle
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                              stride=stride, padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def rotate_feature(self, x, angle):
        """
        旋转特征图
        Args:
            x: 输入特征 [B, C, H, W]
            angle: 旋转角度(度)
        """
        # 将角度转换为弧度
        angle_rad = angle * math.pi / 180.0

        # 构建旋转矩阵
        cos_val = math.cos(angle_rad)
        sin_val = math.sin(angle_rad)

        # 创建仿射变换矩阵 [B, 2, 3]
        B = x.size(0)
        theta = torch.tensor([
            [cos_val, -sin_val, 0],
            [sin_val, cos_val, 0]
        ], dtype=x.dtype, device=x.device).unsqueeze(0).repeat(B, 1, 1)

        # 生成采样网格并进行仿射变换
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        rotated = F.grid_sample(x, grid, mode='bilinear',
                                padding_mode='border', align_corners=False)

        return rotated

    def forward(self, x):
        # 旋转输入特征
        if self.angle != 0:
            x_rotated = self.rotate_feature(x, self.angle)
        else:
            x_rotated = x

        # 卷积操作
        x = self.conv(x_rotated)
        x = self.bn(x)
        x = self.relu(x)

        # 旋转回原始方向
        if self.angle != 0:
            x = self.rotate_feature(x, -self.angle)

        return x


class DirectionalFilter(nn.Module):
    """方向滤波器组 - 使用预定义的方向滤波器"""

    def __init__(self, in_channels, out_channels, num_directions=4):
        super().__init__()
        self.num_directions = num_directions

        # 计算每个方向的通道数，确保可以整除
        self.per_direction_channel = out_channels // num_directions
        self.total_channels = self.per_direction_channel * num_directions

        # 每个方向一个卷积分支
        self.direction_convs = nn.ModuleList([
            nn.Conv2d(in_channels, self.per_direction_channel,
                      kernel_size=3, padding=1, bias=False)
            for _ in range(num_directions)
        ])

        # 如果总通道数不等于目标通道数，添加一个调整层
        if self.total_channels != out_channels:
            self.channel_adjust = nn.Conv2d(self.total_channels, out_channels,
                                            kernel_size=1, bias=False)
        else:
            self.channel_adjust = None

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        # 初始化不同方向的滤波器
        self._init_directional_kernels()

    def _init_directional_kernels(self):
        """初始化方向感知的卷积核"""
        # 为不同方向的卷积层设置初始偏好
        # 0度(水平), 45度, 90度(垂直), 135度
        for idx, conv in enumerate(self.direction_convs):
            angle = idx * 45  # 0, 45, 90, 135度
            # 使用特定方向的初始化策略
            # 这里简化处理,实际可以使用更复杂的方向滤波器初始化
            nn.init.kaiming_normal_(conv.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x):
        # 通过不同方向的滤波器
        direction_features = []
        for conv in self.direction_convs:
            direction_features.append(conv(x))

        # 拼接所有方向的特征
        x = torch.cat(direction_features, dim=1)  # [B, total_channels, H, W]

        # 如果需要调整通道数
        if self.channel_adjust is not None:
            x = self.channel_adjust(x)

        x = self.bn(x)
        x = self.relu(x)

        return x


class OrientationAttention(nn.Module):
    """方向注意力模块 - 自适应选择重要的方向"""

    def __init__(self, channels, num_directions=3):
        super().__init__()
        self.num_directions = num_directions

        # 全局平均池化
        self.gap = nn.AdaptiveAvgPool2d(1)

        # 方向重要性评估网络
        self.direction_importance = nn.Sequential(
            nn.Linear(channels * num_directions, channels),
            nn.ReLU(inplace=True),
            nn.Linear(channels, num_directions),
            nn.Sigmoid()
        )

    def forward(self, direction_features):
        """
        Args:
            direction_features: 列表,包含num_directions个特征图,每个为[B, C, H, W]
        Returns:
            weighted: 加权后的特征 [B, C, H, W]
            weights: 方向权重 [B, num_directions]
        """
        # 拼接所有方向的特征
        stacked = torch.stack(direction_features, dim=1)  # [B, num_dir, C, H, W]
        B, D, C, H, W = stacked.shape

        # 对每个方向的特征进行全局平均池化
        pooled_features = []
        for i in range(D):
            pooled = self.gap(stacked[:, i, :, :, :])  # [B, C, 1, 1]
            pooled_features.append(pooled.squeeze(-1).squeeze(-1))  # [B, C]

        # 拼接所有方向的池化特征
        pooled_cat = torch.cat(pooled_features, dim=1)  # [B, C*D]

        # 生成方向权重
        weights = self.direction_importance(pooled_cat)  # [B, D]

        # 加权融合 - 使用广播机制
        weights_expanded = weights.view(B, D, 1, 1, 1)  # [B, D, 1, 1, 1]
        weighted = (stacked * weights_expanded).sum(dim=1)  # [B, C, H, W]

        return weighted, weights


class DirectionAwareRFB(nn.Module):
    """方向感知RFB模块 - 完整实现"""

    def __init__(self, in_channel, out_channel, num_directions=4, use_rotation=True):
        """
        Args:
            in_channel: 输入通道数
            out_channel: 输出通道数
            num_directions: 方向数量(推荐4或8)
            use_rotation: 是否使用旋转卷积(False则使用方向滤波器)
        """
        super(DirectionAwareRFB, self).__init__()
        self.num_directions = num_directions
        self.use_rotation = use_rotation

        # ==================== 分支0: 1x1卷积基线 ====================
        self.branch0 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
        )

        # ==================== 分支1-3: 多尺度方向感知分支 ====================
        if use_rotation:
            # 使用旋转卷积实现方向感知
            # 分支1: 小尺度 + 多方向
            self.branch1 = self._make_rotated_branch(in_channel, out_channel,
                                                     kernel_sizes=[1, 3],
                                                     dilation=3)

            # 分支2: 中尺度 + 多方向
            self.branch2 = self._make_rotated_branch(in_channel, out_channel,
                                                     kernel_sizes=[1, 5],
                                                     dilation=5)

            # 分支3: 大尺度 + 多方向
            self.branch3 = self._make_rotated_branch(in_channel, out_channel,
                                                     kernel_sizes=[1, 7],
                                                     dilation=7)
        else:
            # 使用方向滤波器实现方向感知
            # 分支1: 小尺度方向感知
            self.branch1 = nn.Sequential(
                BasicConv2d(in_channel, out_channel, 1),
                DirectionalFilter(out_channel, out_channel, num_directions),
                BasicConv2d(out_channel, out_channel, 3, padding=3, dilation=3)
            )

            # 分支2: 中尺度方向感知
            self.branch2 = nn.Sequential(
                BasicConv2d(in_channel, out_channel, 1),
                DirectionalFilter(out_channel, out_channel, num_directions),
                BasicConv2d(out_channel, out_channel, 3, padding=5, dilation=5)
            )

            # 分支3: 大尺度方向感知
            self.branch3 = nn.Sequential(
                BasicConv2d(in_channel, out_channel, 1),
                DirectionalFilter(out_channel, out_channel, num_directions),
                BasicConv2d(out_channel, out_channel, 3, padding=7, dilation=7)
            )

        # ==================== 方向注意力模块 ====================
        self.orientation_attention = OrientationAttention(out_channel, num_directions=3)

        # ==================== 特征融合层 ====================
        # 融合基线分支和方向感知分支
        self.conv_cat = BasicConv2d(2 * out_channel, out_channel, 3, padding=1)

        # 残差连接
        self.conv_res = BasicConv2d(in_channel, out_channel, 1)

        # 最终激活
        self.relu = nn.ReLU(inplace=True)

        # ==================== 边缘增强模块(可选) ====================
        # 遥感图像中道路、河流等有明显边缘
        self.edge_enhance = EdgeEnhanceModule(out_channel)

    def _make_rotated_branch(self, in_channel, out_channel, kernel_sizes, dilation):
        """
        创建带旋转卷积的分支
        Args:
            in_channel: 输入通道
            out_channel: 输出通道
            kernel_sizes: 卷积核尺寸列表 [1, k]表示先1xk再kx1
            dilation: 膨胀率
        """
        k = kernel_sizes[1]
        padding_k = (k - 1) // 2

        # 计算每个方向的角度
        angles = [i * (180 // self.num_directions) for i in range(self.num_directions)]

        # 为每个方向创建旋转卷积
        direction_convs = nn.ModuleList()
        for angle in angles:
            direction_convs.append(
                nn.Sequential(
                    BasicConv2d(in_channel, out_channel, 1),
                    RotatedConv2d(out_channel, out_channel,
                                  kernel_size=(1, k), angle=angle,
                                  padding=(0, padding_k)),
                    RotatedConv2d(out_channel, out_channel,
                                  kernel_size=(k, 1), angle=angle,
                                  padding=(padding_k, 0)),
                    BasicConv2d(out_channel, out_channel, 3,
                                padding=dilation, dilation=dilation)
                )
            )

        return direction_convs

    def forward(self, x):
        """
        前向传播
        Args:
            x: 输入特征 [B, C, H, W]
        Returns:
            out: 输出特征 [B, out_channel, H, W]
            direction_weights: 方向权重(用于可视化)
        """
        # 基线分支
        x0 = self.branch0(x)

        if self.use_rotation:
            # 旋转卷积方式: 每个分支包含多个方向
            # 分支1: 处理所有方向
            x1_directions = [conv(x) for conv in self.branch1]
            # 分支2
            x2_directions = [conv(x) for conv in self.branch2]
            # 分支3
            x3_directions = [conv(x) for conv in self.branch3]

            # 对每个分支的多方向结果求和
            x1 = torch.stack(x1_directions, dim=0).sum(dim=0)
            x2 = torch.stack(x2_directions, dim=0).sum(dim=0)
            x3 = torch.stack(x3_directions, dim=0).sum(dim=0)

            # 方向注意力加权
            direction_features = [x1, x2, x3]
            x_direction, direction_weights = self.orientation_attention(direction_features)
        else:
            # 方向滤波器方式
            x1 = self.branch1(x)
            x2 = self.branch2(x)
            x3 = self.branch3(x)

            # 方向注意力加权
            direction_features = [x1, x2, x3]
            x_direction, direction_weights = self.orientation_attention(direction_features)

        # 融合基线和方向感知特征
        x_cat = self.conv_cat(torch.cat([x0, x_direction], dim=1))

        # 边缘增强
        x_cat = self.edge_enhance(x_cat)

        # 残差连接
        out = self.relu(x_cat + self.conv_res(x))

        return out, direction_weights


class EdgeEnhanceModule(nn.Module):
    """边缘增强模块 - 增强线性结构的表达"""

    def __init__(self, channels):
        super().__init__()

        # Sobel算子风格的边缘检测
        self.edge_conv_h = nn.Conv2d(channels, channels, kernel_size=3,
                                     padding=1, groups=channels, bias=False)
        self.edge_conv_v = nn.Conv2d(channels, channels, kernel_size=3,
                                     padding=1, groups=channels, bias=False)

        # 初始化为Sobel算子
        self._init_sobel_kernels()

        # 边缘特征融合
        self.edge_fusion = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.Sigmoid()
        )

    def _init_sobel_kernels(self):
        """初始化Sobel算子"""
        # 水平Sobel算子
        sobel_h = torch.tensor([[-1, 0, 1],
                                [-2, 0, 2],
                                [-1, 0, 1]], dtype=torch.float32)

        # 垂直Sobel算子
        sobel_v = torch.tensor([[-1, -2, -1],
                                [0, 0, 0],
                                [1, 2, 1]], dtype=torch.float32)

        # 为每个通道复制
        channels = self.edge_conv_h.weight.size(0)
        for i in range(channels):
            self.edge_conv_h.weight.data[i, 0] = sobel_h
            self.edge_conv_v.weight.data[i, 0] = sobel_v

        # 冻结参数(可选,也可以让其学习)
        # self.edge_conv_h.weight.requires_grad = False
        # self.edge_conv_v.weight.requires_grad = False

    def forward(self, x):
        # 提取水平和垂直边缘
        edge_h = self.edge_conv_h(x)
        edge_v = self.edge_conv_v(x)

        # 计算边缘强度
        edge_magnitude = torch.sqrt(edge_h ** 2 + edge_v ** 2 + 1e-8)

        # 融合边缘信息
        edge_features = torch.cat([edge_magnitude, x], dim=1)
        edge_weight = self.edge_fusion(edge_features)

        # 使用边缘权重增强原始特征
        enhanced = x + x * edge_weight

        return enhanced


class MultiScaleDirectionAwareRFB(nn.Module):
    """
    多尺度方向感知RFB模块
    适合作为编码器-解码器之间的桥接模块
    """

    def __init__(self, in_channel, out_channel, scales=[1, 2, 3], num_directions=4):
        """
        Args:
            in_channel: 输入通道数
            out_channel: 输出通道数
            scales: 尺度列表,对应不同的膨胀率
            num_directions: 方向数量
        """
        super().__init__()

        self.scales = scales
        self.num_scales = len(scales)

        # 确保每个尺度的通道数可以被整除，如果不能则调整
        self.per_scale_channel = out_channel // self.num_scales
        self.total_channel = self.per_scale_channel * self.num_scales

        # 为每个尺度创建方向感知RFB
        self.scale_rfbs = nn.ModuleList([
            DirectionAwareRFB(in_channel, self.per_scale_channel,
                              num_directions=num_directions, use_rotation=False)
            for _ in scales
        ])

        # 第一个融合层：处理拼接后的特征
        self.cross_scale_fusion1 = nn.Sequential(
            nn.Conv2d(self.total_channel, out_channel, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channel),
            nn.ReLU(inplace=True)
        )

        # 自适应尺度选择
        self.scale_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channel, self.num_scales, 1),
            nn.Softmax(dim=1)
        )

        # 第二个融合层：处理加权后的特征
        self.cross_scale_fusion2 = nn.Sequential(
            nn.Conv2d(self.total_channel, out_channel, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channel),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        """
        前向传播
        Returns:
            out: 融合后的特征
            scale_weights: 尺度权重
            direction_weights_list: 每个尺度的方向权重
        """
        # 通过不同尺度的方向感知RFB
        scale_features = []
        direction_weights_list = []

        for rfb in self.scale_rfbs:
            feat, dir_weights = rfb(x)
            scale_features.append(feat)
            direction_weights_list.append(dir_weights)

        # 拼接多尺度特征
        multi_scale_feat = torch.cat(scale_features, dim=1)  # [B, total_channel, H, W]

        # 第一次跨尺度融合
        fused = self.cross_scale_fusion1(multi_scale_feat)  # [B, out_channel, H, W]

        # 计算尺度注意力权重
        scale_weights = self.scale_attention(fused)  # [B, num_scales, 1, 1]

        # 使用尺度权重重新加权每个尺度的特征
        weighted_features = []
        for i, feat in enumerate(scale_features):
            weight = scale_weights[:, i:i + 1, :, :]  # [B, 1, 1, 1]
            weighted_features.append(feat * weight)  # [B, per_scale_channel, H, W]

        # 拼接加权后的特征
        weighted_concat = torch.cat(weighted_features, dim=1)  # [B, total_channel, H, W]

        # 第二次融合
        out = self.cross_scale_fusion2(weighted_concat)  # [B, out_channel, H, W]

        return out#, scale_weights, direction_weights_list

