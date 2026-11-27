#!/usr/bin/env python3
"""
改进的电流分布预测模型
基于域内散射场预测电流分布，与field_synthesis_model.py保持一致的标准化方法
主要改进：
1. 使用域内散射场(E_s_domain = E_tot - E_inc)作为输入，更符合物理原理
2. 添加稀疏性损失函数，促进电流分布的稀疏性
3. 添加自适应后处理，过滤预测结果中的噪声
4. 改进的U-Net架构，更好地学习散射体边界
5. 标准化方法与field_synthesis_model.py完全一致，便于后续端到端集成
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import json
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm

# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

class ScatteringCurrentDataset(Dataset):
    """
    基于散射场的电流分布预测数据集
    与field_synthesis_model.py中的域内散射场处理方法保持一致
    
    数据加载说明：
    - 域内散射场: E_s_domain = E_tot - E_inc (2, 64, 64, N_inc) -> 输入，每个视角单独处理
    - 电流分布: (2, 64, 64, N_inc) -> 目标输出
    - 标准化方法与field_synthesis_model.py完全一致，便于后续端到端集成
    """
    
    def __init__(self, data_dir, mode='single_view', normalize=True, norm_stats=None):
        """
        Args:
            data_dir: 数据目录路径
            mode: 'single_view' 或 'multi_view'
            normalize: 是否标准化数据
            norm_stats: 预计算的标准化统计量 {'e_s_mean': array, 'e_s_std': array, 'j_mean': float, 'j_std': float}
                       如果提供，则使用这些统计量；否则从当前数据集计算（仅用于训练集）
                       注意：e_s_mean和e_s_std使用与field_synthesis_model.py完全一致的计算方法
        """
        self.data_dir = Path(data_dir)
        self.mode = mode
        self.normalize = normalize
        self.norm_stats = norm_stats
        
        # 获取所有样本目录
        self.sample_dirs = []
        for item in self.data_dir.iterdir():
            if item.is_dir() and item.name.isdigit():
                # 检查必要文件是否存在
                if (item / 'E_tot_full_64x64.npy').exists() and (item / 'J_full_64x64.npy').exists():
                    self.sample_dirs.append(item)
        
        self.sample_dirs.sort(key=lambda x: int(x.name))
        print(f"Found {len(self.sample_dirs)} valid samples")
        
        # 加载入射场数据
        self._load_incident_field()
        
        # Get data dimension info
        self._get_data_info()
        
        # Calculate or set normalization parameters
        if self.normalize:
            if self.norm_stats is not None:
                # Use pre-provided normalization statistics (validation/test set)
                self.e_s_mean = self.norm_stats['e_s_mean']
                self.e_s_std = self.norm_stats['e_s_std']
                self.j_mean = self.norm_stats['j_mean']
                self.j_std = self.norm_stats['j_std']
                print(f"Using pre-provided normalization parameters:")
                print(f"  Scattering field: mean shape={np.array(self.e_s_mean).shape}, std shape={np.array(self.e_s_std).shape}")
                print(f"  Current: mean={self.j_mean:.2e}, std={self.j_std:.2e}")
            else:
                # Calculate normalization statistics from current dataset (training set only)
                self._compute_normalization_stats()
    
    def _load_incident_field(self):
        """加载基础入射场数据"""
        e_inc_real = np.load(self.data_dir / 'E_inc_real.npy')  # (4096, N_inc)
        e_inc_imag = np.load(self.data_dir / 'E_inc_imag.npy')  # (4096, N_inc)
        
        # 重塑为 (2, 64, 64, N_inc) 格式，使用C-order（与总场保存格式一致）
        self.N_inc = e_inc_real.shape[1]
        e_inc_real_reshaped = e_inc_real.reshape(64, 64, self.N_inc, order='C')
        e_inc_imag_reshaped = e_inc_imag.reshape(64, 64, self.N_inc, order='C')
        
        self.E_inc = np.zeros((2, 64, 64, self.N_inc))
        self.E_inc[0] = e_inc_real_reshaped  # 实部
        self.E_inc[1] = e_inc_imag_reshaped  # 虚部
        
        print(f"Incident field shape: {self.E_inc.shape}")
    
    def _get_data_info(self):
        """Get data dimension information"""
        # Load first sample to get dimension info
        sample_dir = self.sample_dirs[0]
        e_tot = np.load(sample_dir / 'E_tot_full_64x64.npy')
        print(f"Data dimension info:")
        print(f"  - Grid size: 64x64")
        print(f"  - Number of incident angles N_inc: {self.N_inc}")
        print(f"  - Total field shape: {e_tot.shape}")
        print(f"  - Incident field shape: {self.E_inc.shape}")
    
    def _compute_normalization_stats(self):
        """
        计算标准化统计量（使用散射场）
        与field_synthesis_model.py中的域内散射场标准化方法保持一致
        """
        print("Computing normalization statistics using scattering field (compatible with field_synthesis_model)...")
        
        all_e_s_domain = []  # 域内散射场数据（与field_synthesis_model保持一致的命名）
        all_j = []           # 电流数据
        
        # 从部分样本计算统计量以节省内存
        sample_count = min(50, len(self.sample_dirs))
        
        for sample_dir in tqdm(self.sample_dirs[:sample_count]):
            # 加载总场
            e_tot = np.load(sample_dir / 'E_tot_full_64x64.npy')  # (2, 64, 64, N_inc)
            
            # 计算域内散射场 E_s_domain = E_tot - E_inc （与field_synthesis_model保持一致）
            e_s_domain = e_tot - self.E_inc  # (2, 64, 64, N_inc)
            
            # 加载电流
            j = np.load(sample_dir / 'J_full_64x64.npy')  # (2, 64, 64, N_inc)
            
            if self.mode == 'single_view':
                # 单视角模式：每个入射角单独处理（与field_synthesis_model保持一致）
                for view_idx in range(self.N_inc):
                    e_s_domain_view = e_s_domain[:, :, :, view_idx]  # (2, 64, 64)
                    j_view = j[:, :, :, view_idx]                    # (2, 64, 64)
                    all_e_s_domain.append(e_s_domain_view)
                    all_j.append(j_view)
            else:
                # 多视角模式：保持所有视角
                all_e_s_domain.append(e_s_domain)
                all_j.append(j)
        
        all_e_s_domain = np.array(all_e_s_domain)
        all_j = np.array(all_j)
        
        if self.mode == 'single_view':
            # 域内散射场标准化参数（与field_synthesis_model完全一致）
            self.e_s_mean = np.mean(all_e_s_domain, axis=0)  # (2, 64, 64)
            self.e_s_std = np.std(all_e_s_domain, axis=0) + 1e-8  # (2, 64, 64)
            
            # 计算电流的全局统计量
            self.j_mean = np.mean(all_j)
            self.j_std = np.std(all_j) + 1e-8
        else:
            # 多视角模式的统计量计算（与field_synthesis_model完全一致）
            self.e_s_mean = np.mean(all_e_s_domain, axis=(0, 3, 4))  # (2, 64, 64) - 注意这里修正了轴索引
            self.e_s_std = np.std(all_e_s_domain, axis=(0, 3, 4)) + 1e-8  # (2, 64, 64)
            
            self.j_mean = np.mean(all_j)
            self.j_std = np.std(all_j) + 1e-8
        
        print(f"Normalization statistics computed (field_synthesis_model compatible):")
        print(f"  Domain scattering field mean shape: {self.e_s_mean.shape}")
        print(f"  Domain scattering field std shape: {self.e_s_std.shape}")
        print(f"  Current mean: {self.j_mean:.2e}")
        print(f"  Current std: {self.j_std:.2e}")
    
    def get_normalization_stats(self):
        """返回标准化统计量"""
        if not self.normalize:
            return None
        
        return {
            'e_s_mean': self.e_s_mean,
            'e_s_std': self.e_s_std,
            'j_mean': self.j_mean,
            'j_std': self.j_std
        }
    
    def __len__(self):
        if self.mode == 'single_view':
            return len(self.sample_dirs) * self.N_inc
        else:
            return len(self.sample_dirs)
    
    def __getitem__(self, idx):
        if self.mode == 'single_view':
            # 单视角模式：每个入射角作为一个独立样本
            sample_idx = idx // self.N_inc
            view_idx = idx % self.N_inc
            
            sample_dir = self.sample_dirs[sample_idx]
            
            # 加载总场数据
            e_tot = np.load(sample_dir / 'E_tot_full_64x64.npy')  # (2, 64, 64, N_inc)
            e_tot_view = e_tot[:, :, :, view_idx]  # (2, 64, 64)
            
            # 计算散射场
            e_inc_view = self.E_inc[:, :, :, view_idx]  # (2, 64, 64)
            e_s_view = e_tot_view - e_inc_view  # (2, 64, 64)
            
            # 加载电流分布数据
            j = np.load(sample_dir / 'J_full_64x64.npy')  # (2, 64, 64, N_inc)
            j_view = j[:, :, :, view_idx]  # (2, 64, 64)
            
            # 标准化
            if self.normalize:
                e_s_view = (e_s_view - self.e_s_mean) / self.e_s_std
                j_view = (j_view - self.j_mean) / self.j_std
            
            return {
                'e_s': torch.FloatTensor(e_s_view),      # 散射场作为输入
                'j_gt': torch.FloatTensor(j_view),       # 电流分布作为目标
                'e_tot': torch.FloatTensor(e_tot_view),  # 保留总场用于参考
                'e_inc': torch.FloatTensor(e_inc_view),  # 保留入射场用于参考
                'sample_idx': sample_idx,
                'view_idx': view_idx
            }
        
        else:
            # 多视角模式：所有入射角作为一个样本
            sample_dir = self.sample_dirs[idx]
            
            # 加载总场数据
            e_tot = np.load(sample_dir / 'E_tot_full_64x64.npy')  # (2, 64, 64, N_inc)
            
            # 计算散射场
            e_s = e_tot - self.E_inc  # (2, 64, 64, N_inc)
            
            # 加载电流分布数据
            j = np.load(sample_dir / 'J_full_64x64.npy')  # (2, 64, 64, N_inc)
            
            # 标准化（多视角模式的标准化需要特殊处理）
            if self.normalize:
                # 简化处理，可根据需要优化
                pass
            
            return {
                'e_s': torch.FloatTensor(e_s),
                'j_gt': torch.FloatTensor(j),
                'e_tot': torch.FloatTensor(e_tot),
                'e_inc': torch.FloatTensor(self.E_inc),
                'sample_idx': idx
            }

class ImprovedDoubleConv(nn.Module):
    """改进的双卷积块，添加注意力机制"""
    def __init__(self, in_channels, out_channels, use_attention=False):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True)
        )
        
        # 可选的注意力机制
        self.use_attention = use_attention
        if use_attention:
            self.attention = nn.Sequential(
                nn.Conv2d(out_channels, out_channels // 4, kernel_size=1),
                nn.ReLU(True),
                nn.Conv2d(out_channels // 4, out_channels, kernel_size=1),
                nn.Sigmoid()
            )
    
    def forward(self, x):
        x = self.double_conv(x)
        if self.use_attention:
            attention_weights = self.attention(x)
            x = x * attention_weights
        return x

class ImprovedUNet(nn.Module):
    """
    改进的U-Net架构，专门用于稀疏电流分布预测
    """
    def __init__(self, n_channels=2, n_classes=2):
        super(ImprovedUNet, self).__init__()
        
        # 编码器 (下采样) - 添加注意力机制
        self.inc = ImprovedDoubleConv(n_channels, 64, use_attention=True)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), ImprovedDoubleConv(64, 128, use_attention=True))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), ImprovedDoubleConv(128, 256, use_attention=True))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), ImprovedDoubleConv(256, 512, use_attention=False))

        # 解码器 (上采样)
        self.up1 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv1 = ImprovedDoubleConv(512, 256, use_attention=True)
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv2 = ImprovedDoubleConv(256, 128, use_attention=True)
        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv3 = ImprovedDoubleConv(128, 64, use_attention=True)

        # 输出层 - 添加一个额外的卷积层来细化结果
        self.pre_out = nn.Conv2d(64, 32, kernel_size=3, padding=1)
        self.outc = nn.Conv2d(32, n_classes, kernel_size=1)
        
        # Dropout用于正则化
        self.dropout = nn.Dropout2d(0.1)

    def forward(self, x):
        # 编码器路径
        x1 = self.inc(x)  # (batch_size, 64, 64, 64)
        x2 = self.down1(x1)  # (batch_size, 128, 32, 32)
        x3 = self.down2(x2)  # (batch_size, 256, 16, 16)
        x4 = self.down3(x3)  # (batch_size, 512, 8, 8)

        # 解码器路径
        u1 = self.up1(x4)  # (batch_size, 256, 16, 16)
        u1 = torch.cat([u1, x3], dim=1)  # (batch_size, 512, 16, 16)
        u1 = self.conv1(u1)  # (batch_size, 256, 16, 16)

        u2 = self.up2(u1)  # (batch_size, 128, 32, 32)
        u2 = torch.cat([u2, x2], dim=1)  # (batch_size, 256, 32, 32)
        u2 = self.conv2(u2)  # (batch_size, 128, 32, 32)
        
        u3 = self.up3(u2)  # (batch_size, 64, 64, 64)
        u3 = torch.cat([u3, x1], dim=1)  # (batch_size, 128, 64, 64)
        u3 = self.conv3(u3)  # (batch_size, 64, 64, 64)

        # 输出层
        u3 = self.dropout(u3)  # 添加dropout
        pre_out = F.relu(self.pre_out(u3))  # (batch_size, 32, 64, 64)
        logits = self.outc(pre_out)  # (batch_size, 2, 64, 64)
        
        return logits

class ImprovedCurrentPredictionTrainer:
    """改进的电流分布预测训练器"""
    
    def __init__(self, model, train_loader, val_loader, device, lr=1e-3, sparsity_weight=0.01):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.sparsity_weight = sparsity_weight
        
        self.optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=10, verbose=True
        )
        
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
    
    def compute_improved_loss(self, j_pred, j_gt):
        """
        改进的损失函数，添加稀疏性约束
        """
        # 基本MSE损失
        mse_loss = F.mse_loss(j_pred, j_gt)
        
        # MAE损失
        mae_loss = F.l1_loss(j_pred, j_gt)
        
        # 稀疏性损失 - 促进预测结果的稀疏性
        j_magnitude = torch.sqrt(j_pred[:, 0]**2 + j_pred[:, 1]**2)
        sparsity_loss = torch.mean(j_magnitude)
        
        # 散射体边界损失 - 基于真实电流的稀疏模式
        j_gt_magnitude = torch.sqrt(j_gt[:, 0]**2 + j_gt[:, 1]**2)
        gt_mask = (j_gt_magnitude > 1e-10).float()
        pred_mask = (j_magnitude > 1e-10).float()
        
        # 鼓励预测的非零区域与真实非零区域重叠
        mask_loss = F.binary_cross_entropy(torch.sigmoid(j_magnitude * 1000), gt_mask)
        
        # 组合损失
        total_loss = (mse_loss + 
                     0.1 * mae_loss + 
                     self.sparsity_weight * sparsity_loss + 
                     0.05 * mask_loss)
        
        return total_loss, {
            'mse': mse_loss.item(),
            'mae': mae_loss.item(),
            'sparsity': sparsity_loss.item(),
            'mask': mask_loss.item(),
            'total': total_loss.item()
        }
    
    def train_epoch(self):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        loss_components = {'mse': 0, 'mae': 0, 'sparsity': 0, 'mask': 0}
        num_batches = 0
        
        for batch in tqdm(self.train_loader, desc="Training"):
            e_s = batch['e_s'].to(self.device)  # 使用散射场作为输入
            j_gt = batch['j_gt'].to(self.device)
            
            self.optimizer.zero_grad()
            
            # 前向传播
            j_pred = self.model(e_s)
            
            # 计算改进的损失
            loss, components = self.compute_improved_loss(j_pred, j_gt)
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            for key in loss_components:
                loss_components[key] += components[key]
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        self.train_losses.append(avg_loss)
        
        # 打印损失组件
        print(f"  训练损失组件:")
        for key in loss_components:
            avg_component = loss_components[key] / num_batches
            print(f"    {key}: {avg_component:.6f}")
        
        return avg_loss
    
    def validate_epoch(self):
        """验证一个epoch"""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                e_s = batch['e_s'].to(self.device)  # 使用散射场作为输入
                j_gt = batch['j_gt'].to(self.device)
                
                # 前向传播
                j_pred = self.model(e_s)
                
                # 计算损失
                loss, _ = self.compute_improved_loss(j_pred, j_gt)
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        self.val_losses.append(avg_loss)
        return avg_loss
    
    def save_best_model(self):
        """保存最佳模型"""
        torch.save(self.model.state_dict(), 'best_scattering_current_prediction_model.pth')
        print(f"新的最佳散射场模型已保存！验证损失: {self.best_val_loss:.6f}")
    
    def plot_losses(self):
        """绘制损失曲线"""
        plt.figure(figsize=(10, 6))
        plt.plot(self.train_losses, label='Train Loss')
        plt.plot(self.val_losses, label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Scattering-Based Current Prediction Training and Validation Losses')
        plt.legend()
        plt.grid(True)
        plt.savefig('scattering_current_prediction_losses.png', dpi=300, bbox_inches='tight')
        plt.show()

def adaptive_current_filtering(j_pred, true_epsilon=None, percentile=85):
    """
    自适应电流过滤函数
    解决散射体检测过度的问题
    
    Args:
        j_pred: 预测的电流分布 (2, 64, 64)
        true_epsilon: 真实介电常数分布（如果可用）
        percentile: 用于确定阈值的百分位数
    
    Returns:
        过滤后的电流分布
    """
    # 计算电流幅值
    j_magnitude = np.sqrt(j_pred[0]**2 + j_pred[1]**2)
    
    if true_epsilon is not None:
        # 如果有真实介电常数，使用它来指导过滤
        true_scatterer_mask = (true_epsilon > 1.01)
        true_scatterer_count = np.sum(true_scatterer_mask)
        
        # 选择前N个最大的电流点，N基于真实散射体数量
        flat_magnitude = j_magnitude.flatten()
        sorted_indices = np.argsort(flat_magnitude)[::-1]
        
        # 允许一定的余量（20%）
        target_count = int(true_scatterer_count * 1.2)
        target_count = min(target_count, len(flat_magnitude))
        
        if target_count > 0:
            threshold_idx = sorted_indices[target_count-1]
            adaptive_threshold = flat_magnitude[threshold_idx]
        else:
            adaptive_threshold = np.max(flat_magnitude) * 0.1
    else:
        # 使用统计方法确定阈值
        adaptive_threshold = np.percentile(j_magnitude.flatten(), percentile)
        
        # 确保阈值不会太小
        min_threshold = np.max(j_magnitude) * 0.01
        adaptive_threshold = max(adaptive_threshold, min_threshold)
    
    # 应用阈值过滤
    mask = j_magnitude > adaptive_threshold
    
    j_filtered = j_pred.copy()
    j_filtered[0][~mask] = 0
    j_filtered[1][~mask] = 0
    
    print(f"自适应过滤: 阈值={adaptive_threshold:.2e}, 保留点数={np.sum(mask)}")
    
    return j_filtered

def predict_current_from_scattering(model, e_s_data, norm_stats, true_epsilon=None):
    """
    基于散射场预测电流分布（带过滤）
    
    Args:
        model: 训练好的模型
        e_s_data: 散射场数据 (2, 64, 64)
        norm_stats: 标准化统计量字典
        true_epsilon: 真实介电常数（用于自适应过滤）
    
    Returns:
        j_pred: 原始预测电流
        j_filtered: 过滤后的电流
    """
    # 标准化输入散射场
    if norm_stats is not None:
        e_s_normalized = (e_s_data - norm_stats['e_s_mean']) / norm_stats['e_s_std']
    else:
        e_s_normalized = e_s_data
    
    # 预测
    e_s_tensor = torch.FloatTensor(e_s_normalized).unsqueeze(0).to(device)
    
    with torch.no_grad():
        j_pred_tensor = model(e_s_tensor)
    
    j_pred_normalized = j_pred_tensor.squeeze(0).cpu().numpy()
    
    # 反标准化电流
    if norm_stats is not None:
        j_pred = j_pred_normalized * norm_stats['j_std'] + norm_stats['j_mean']
    else:
        j_pred = j_pred_normalized
    
    # 应用自适应过滤
    j_filtered = adaptive_current_filtering(j_pred, true_epsilon)
    
    return j_pred, j_filtered

def predict_current_with_filtering(model, e_tot_data, e_inc_data, norm_stats, true_epsilon=None):
    """
    带过滤的电流预测函数（兼容性包装）
    从总场和入射场计算散射场，然后预测电流
    
    Args:
        model: 训练好的模型
        e_tot_data: 总场数据 (2, 64, 64)
        e_inc_data: 入射场数据 (2, 64, 64)
        norm_stats: 标准化统计量字典
        true_epsilon: 真实介电常数（用于自适应过滤）
    """
    # 计算散射场
    e_s_data = e_tot_data - e_inc_data
    
    # 使用散射场预测电流
    return predict_current_from_scattering(model, e_s_data, norm_stats, true_epsilon)

def compute_permittivity_from_filtered_current(e_tot_data, j_filtered_data):
    """
    使用过滤后的电流计算介电常数
    """
    from python_forward_solver.config import Config
    
    # 转换为复数形式
    E_tot_2d = e_tot_data[0] + 1j * e_tot_data[1]
    J_2d = j_filtered_data[0] + 1j * j_filtered_data[1]
    
    # 展平
    E_tot_vector = E_tot_2d.flatten()
    J_vector = J_2d.flatten()
    
    # 物理常数
    omega = Config.omega
    eps_0 = Config.eps_0
    Mx = Config.Mx
    
    # 找到非零电流位置
    scatterer_mask = np.abs(J_vector) > 1e-12
    
    # 初始化介电常数矩阵
    epsil_reconstructed = np.ones((Mx, Mx), dtype=float)
    
    if np.sum(scatterer_mask) == 0:
        return epsil_reconstructed, 0, 0
    
    # 获取散射体区域的值
    J_scatterer = J_vector[scatterer_mask]
    E_tot_scatterer = E_tot_vector[scatterer_mask]
    
    # 计算介电常数
    denominator = -1j * omega * eps_0 * E_tot_scatterer
    safe_mask = np.abs(denominator) > 1e-12
    
    eps_r_scatterer = np.ones(len(J_scatterer), dtype=complex)
    eps_r_scatterer[safe_mask] = 1 + J_scatterer[safe_mask] / denominator[safe_mask]
    
    # 放回二维矩阵
    epsil_reconstructed_flat = np.ones(Mx*Mx, dtype=complex)
    epsil_reconstructed_flat[scatterer_mask] = eps_r_scatterer
    epsil_reconstructed = np.real(epsil_reconstructed_flat.reshape((Mx, Mx)))
    
    return epsil_reconstructed, np.sum(scatterer_mask), np.sum(safe_mask)

# 为了向后兼容，保持原始类名
UNet = ImprovedUNet
CurrentPredictionTrainer = ImprovedCurrentPredictionTrainer
CurrentPredictionDataset = ScatteringCurrentDataset  # 新的基于散射场的数据集类

def test_improved_model():
    """测试改进的模型"""
    print("测试基于域内散射场的改进U-Net模型结构...")
    
    # 创建模型
    model = ImprovedUNet().to(device)
    
    # 测试数据（域内散射场）
    batch_size = 4
    test_e_s_domain = torch.randn(batch_size, 2, 64, 64).to(device)
    
    # 前向传播
    pred_j = model(test_e_s_domain)
    
    print(f"基于域内散射场的改进U-Net模型测试:")
    print(f"  输入形状 (域内散射场): {test_e_s_domain.shape}")
    print(f"  输出形状 (电流): {pred_j.shape}")
    print(f"  期望输出形状: ({batch_size}, 2, 64, 64)")
    print(f"  测试通过: {pred_j.shape == (batch_size, 2, 64, 64)}")
    print(f"  参数数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  物理原理: 域内散射场 E_s_domain = E_tot - E_inc → 电流分布 J")
    print(f"  标准化兼容性: 与field_synthesis_model.py完全一致")

if __name__ == '__main__':
    test_improved_model() 