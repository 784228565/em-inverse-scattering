#!/usr/bin/env python3
"""
散射场精修模型 (Scattering Field Refinement Model)
使用U-Net架构对粗糙预测的域内散射场进行精修

作者: 基于您的需求设计
"""

import torch
import torch.nn as nn

class ConvBlock(nn.Module):
    """(卷积 => BN => ReLU) * 2"""
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class Down(nn.Module):
    """下采样模块：最大池化 + 双卷积"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            ConvBlock(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)

class Up(nn.Module):
    """上采样模块：转置卷积 + 双卷积"""
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        # 如果使用双线性插值，则用常规卷积调整通道数
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = ConvBlock(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = ConvBlock(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # 拼接跳跃连接的特征图 (x2)
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class RefinementUNet(nn.Module):
    """
    散射场精修U-Net模型 (SFR-UNet)
    输入: 粗糙的域内散射场 (2, 64, 64)
    输出: 精修后的域内散射场 (2, 64, 64)
    """
    def __init__(self, n_channels=2, n_classes=2, bilinear=True):
        super(RefinementUNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = ConvBlock(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)
        
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = OutConv(64, n_classes)

    def forward(self, x):
        # x: [B, 2, 64, 64] - 输入的粗糙预测
        input_field = x  # 保存输入
        
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        
        # 输出修正量
        correction = self.outc(x)
        
        # 残差连接：原始输入 + 学习到的修正 = 精修后的结果
        return input_field + correction


def test_refinement_model():
    """测试精修模型"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建模型
    model = RefinementUNet(n_channels=2, n_classes=2).to(device)
    
    # 测试数据
    batch_size = 4
    test_input = torch.randn(batch_size, 2, 64, 64).to(device)
    
    # 前向传播
    output = model(test_input)
    
    print(f"精修模型测试:")
    print(f"  输入形状: {test_input.shape}")
    print(f"  输出形状: {output.shape}")
    print(f"  期望输出形状: ({batch_size}, 2, 64, 64)")
    print(f"  测试通过: {output.shape == (batch_size, 2, 64, 64)}")
    print(f"  模型参数数量: {sum(p.numel() for p in model.parameters()):,}")


if __name__ == '__main__':
    test_refinement_model() 