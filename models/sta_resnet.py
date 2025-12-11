import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialAttention(nn.Module):
    """空间注意力模块"""
    def __init__(self, in_channels):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(in_channels, 1, kernel_size=7, padding=3)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # x: [B, C, H, W]
        attention = self.conv(x)
        attention = self.sigmoid(attention)
        return x * attention


class TemporalAttention(nn.Module):
    """时间注意力模块"""
    def __init__(self, channels):
        super(TemporalAttention, self).__init__()
        self.fc1 = nn.Linear(channels, channels // 4)
        self.fc2 = nn.Linear(channels // 4, channels)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # x: [B, T, C, H, W] -> [B, T, C*H*W]
        B, T, C, H, W = x.shape
        x_flat = x.view(B, T, C * H * W)
        
        # 全局平均池化
        avg_pool = torch.mean(x_flat, dim=2, keepdim=True)  # [B, T, 1]
        avg_pool = avg_pool.squeeze(-1)  # [B, T]
        
        # 注意力权重
        attention = self.fc1(avg_pool)
        attention = self.relu(attention)
        attention = self.fc2(attention)
        attention = self.sigmoid(attention)  # [B, T]
        
        # 应用注意力
        attention = attention.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)  # [B, T, 1, 1, 1]
        return x * attention


class ResidualBlock(nn.Module):
    """残差块"""
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        
        # 如果输入输出通道数不同或stride不为1，需要下采样
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out += identity
        out = self.relu(out)
        
        return out


class STA_ResNet(nn.Module):
    """STA-ResNet模型：结合空间-时间注意力的ResNet"""
    def __init__(self, in_channels=2, num_res_blocks=4, base_channels=64):
        super(STA_ResNet, self).__init__()
        
        # 初始卷积层
        self.initial_conv = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        
        # 残差块层
        self.res_layers = nn.ModuleList()
        channels = base_channels
        for i in range(num_res_blocks):
            self.res_layers.append(
                ResidualBlock(channels, channels, stride=1)
            )
        
        # 空间注意力模块
        self.spatial_attention = SpatialAttention(base_channels)
        
        # 时间注意力模块（用于处理时间序列）
        self.temporal_attention = TemporalAttention(base_channels)
        
        # 上采样层（恢复到原始尺寸）
        # 使用双线性插值 + 卷积，更精确地恢复尺寸
        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(base_channels, base_channels // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels // 2),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(base_channels // 2, base_channels // 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels // 4),
            nn.ReLU()
        )
        
        # 输出层
        self.output_conv = nn.Conv2d(base_channels // 4, in_channels, kernel_size=3, padding=1)
        
    def forward(self, x):
        # x: [B, C, H, W] 或 [B, T, C, H, W]
        if len(x.shape) == 5:
            # 处理时间序列输入
            B, T, C, H, W = x.shape
            x = x.view(B * T, C, H, W)
            is_temporal = True
        else:
            is_temporal = False
        
        # 初始特征提取
        x = self.initial_conv(x)
        
        # 残差块
        for res_block in self.res_layers:
            x = res_block(x)
        
        # 空间注意力
        x = self.spatial_attention(x)
        
        # 如果输入是时间序列，应用时间注意力
        if is_temporal:
            _, C, H, W = x.shape
            x = x.view(B, T, C, H, W)
            x = self.temporal_attention(x)
            x = x.view(B * T, C, H, W)
        
        # 上采样
        x = self.upsample(x)
        
        # 如果尺寸不完全匹配，进行裁剪或填充
        # 输出
        x = self.output_conv(x)
        
        if is_temporal:
            _, C, H, W = x.shape
            x = x.view(B, T, C, H, W)
        
        return x


def create_sta_resnet(in_channels=2, num_res_blocks=4, base_channels=64):
    """创建STA-ResNet模型"""
    return STA_ResNet(in_channels=in_channels, 
                     num_res_blocks=num_res_blocks, 
                     base_channels=base_channels)


if __name__ == "__main__":
    # 测试模型
    model = create_sta_resnet(in_channels=2, num_res_blocks=4, base_channels=64)
    
    # 测试单帧输入
    x_single = torch.randn(4, 2, 64, 64)
    out_single = model(x_single)
    print(f"单帧输入形状: {x_single.shape} -> 输出形状: {out_single.shape}")
    
    # 测试时间序列输入
    x_temporal = torch.randn(2, 5, 2, 64, 64)
    out_temporal = model(x_temporal)
    print(f"时间序列输入形状: {x_temporal.shape} -> 输出形状: {out_temporal.shape}")
    
    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")

