#!/usr/bin/env python3
"""
电磁逆散射机器学习框架
第一步：利用入射场和远场散射场数据预测兴趣区域总场

数据格式说明：
- 远场散射场 E_s: (N_rec, N_inc) -> 保存为 E_s_real.npy, E_s_imag.npy
- 总场 E_tot_full: (2, 64, 64, N_inc) -> 保存为 E_tot_full_64x64.npy
- 入射场 E_inc: (4096, N_inc) -> 保存为 E_inc_real.npy, E_inc_imag.npy (基础文件)

作者: 基于您的需求设计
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

class EMScatteringDataset(Dataset):
    """
    电磁散射数据集
    
    数据加载说明：
    - 远场散射场: (N_rec, N_inc) 复数 -> 展平为 (N_rec * N_inc * 2,) 实数向量
    - 总场: (2, 64, 64, N_inc) -> 目标输出
    - 入射场: (4096, N_inc) -> 重塑为 (2, 64, 64, N_inc) 后用于计算域内散射场
    """
    
    def __init__(self, data_dir, mode='single_view', normalize=True):
        """
        Args:
            data_dir: 数据目录路径
            mode: 'single_view' 或 'multi_view'
            normalize: 是否标准化数据
        """
        self.data_dir = Path(data_dir)
        self.mode = mode
        self.normalize = normalize
        
        # 获取所有样本目录
        self.sample_dirs = []
        for item in self.data_dir.iterdir():
            if item.is_dir() and item.name.isdigit():
                # 检查必要文件是否存在
                if (item / 'E_s_real.npy').exists() and (item / 'E_tot_full_64x64.npy').exists():
                    self.sample_dirs.append(item)
        
        self.sample_dirs.sort(key=lambda x: int(x.name))
        print(f"找到 {len(self.sample_dirs)} 个有效样本")
        
        # 加载基础入射场数据
        self._load_incident_field()
        
        # 获取数据维度信息
        self._get_data_info()
        
        # 计算标准化参数
        if self.normalize:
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
        
        print(f"入射场形状: {self.E_inc.shape}")
    
    def _get_data_info(self):
        """获取数据维度信息"""
        # 加载第一个样本获取维度信息
        sample_dir = self.sample_dirs[0]
        
        e_s_real = np.load(sample_dir / 'E_s_real.npy')  # (N_rec, N_inc)
        self.N_rec = e_s_real.shape[0]
        
        print(f"数据维度信息:")
        print(f"  - 接收器数量 N_rec: {self.N_rec}")
        print(f"  - 入射源数量 N_inc: {self.N_inc}")
        print(f"  - 远场数据维度: ({self.N_rec}, {self.N_inc})")
        print(f"  - 总场数据维度: (2, 64, 64, {self.N_inc})")
    
    def _compute_normalization_stats(self):
        """计算标准化统计量"""
        print("计算标准化统计量...")
        
        # 收集所有数据计算统计量
        all_e_s = []
        all_e_tot = []
        all_e_s_domain = []
        
        for sample_dir in tqdm(self.sample_dirs[:min(50, len(self.sample_dirs))]):  # 用前50个样本估计
            # 远场散射场
            e_s_real = np.load(sample_dir / 'E_s_real.npy')
            e_s_imag = np.load(sample_dir / 'E_s_imag.npy')
            
            if self.mode == 'single_view':
                # 单视角模式：收集每个视角的数据分别进行统计
                for view_idx in range(self.N_inc):
                    e_s_view_real = e_s_real[:, view_idx]  # (N_rec,)
                    e_s_view_imag = e_s_imag[:, view_idx]  # (N_rec,)
                    e_s_flat = np.concatenate([e_s_view_real, e_s_view_imag])  # (2*N_rec,)
                    all_e_s.append(e_s_flat)
            else:
                # 多视角模式：展平所有数据
                e_s_flat = np.concatenate([e_s_real.flatten(), e_s_imag.flatten()])
                all_e_s.append(e_s_flat)
            
            # 总场
            e_tot = np.load(sample_dir / 'E_tot_full_64x64.npy')  # (2, 64, 64, N_inc)
            
            # 计算域内散射场 (E_tot - E_inc)
            e_s_domain = e_tot - self.E_inc
            
            if self.mode == 'single_view':
                # 单视角模式：收集每个视角的数据
                for view_idx in range(self.N_inc):
                    e_tot_view = e_tot[:, :, :, view_idx]  # (2, 64, 64)
                    e_s_domain_view = e_s_domain[:, :, :, view_idx]  # (2, 64, 64)
                    all_e_tot.append(e_tot_view)
                    all_e_s_domain.append(e_s_domain_view)
            else:
                # 多视角模式：保持原始维度
                all_e_tot.append(e_tot)
                all_e_s_domain.append(e_s_domain)
        
        # 计算统计量
        all_e_s = np.array(all_e_s)
        all_e_tot = np.array(all_e_tot)
        all_e_s_domain = np.array(all_e_s_domain)
        
        # 远场散射场标准化参数
        self.e_s_mean = np.mean(all_e_s, axis=0)
        self.e_s_std = np.std(all_e_s, axis=0) + 1e-8
        
        # 总场标准化参数
        if self.mode == 'single_view':
            self.e_tot_mean = np.mean(all_e_tot, axis=0)  # (2, 64, 64)
            self.e_tot_std = np.std(all_e_tot, axis=0) + 1e-8
            
            # 域内散射场标准化参数
            self.e_s_domain_mean = np.mean(all_e_s_domain, axis=0)  # (2, 64, 64)
            self.e_s_domain_std = np.std(all_e_s_domain, axis=0) + 1e-8
        else:
            self.e_tot_mean = np.mean(all_e_tot, axis=(0, 3, 4))  # (2, 64, 64)
            self.e_tot_std = np.std(all_e_tot, axis=(0, 3, 4)) + 1e-8
            
            # 域内散射场标准化参数
            self.e_s_domain_mean = np.mean(all_e_s_domain, axis=(0, 3, 4))  # (2, 64, 64)
            self.e_s_domain_std = np.std(all_e_s_domain, axis=(0, 3, 4)) + 1e-8
        
        print("标准化统计量计算完成")
    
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
            
            # 加载远场散射场数据
            e_s_real = np.load(sample_dir / 'E_s_real.npy')  # (N_rec, N_inc)
            e_s_imag = np.load(sample_dir / 'E_s_imag.npy')  # (N_rec, N_inc)
            
            # 提取特定视角的数据并展平
            e_s_view_real = e_s_real[:, view_idx]  # (N_rec,)
            e_s_view_imag = e_s_imag[:, view_idx]  # (N_rec,)
            e_s_input = np.concatenate([e_s_view_real, e_s_view_imag])  # (2*N_rec,)
            
            # 加载总场数据
            e_tot = np.load(sample_dir / 'E_tot_full_64x64.npy')  # (2, 64, 64, N_inc)
            e_tot_view = e_tot[:, :, :, view_idx]  # (2, 64, 64)
            
            # 计算域内散射场 (E_tot - E_inc)
            e_inc_view = self.E_inc[:, :, :, view_idx]  # (2, 64, 64)
            e_s_domain_view = e_tot_view - e_inc_view  # (2, 64, 64)
            
            # 标准化
            if self.normalize:
                e_s_input = (e_s_input - self.e_s_mean) / self.e_s_std
                e_s_domain_view = (e_s_domain_view - self.e_s_domain_mean) / self.e_s_domain_std
            
            return {
                'e_s_far': torch.FloatTensor(e_s_input),
                'e_s_domain_gt': torch.FloatTensor(e_s_domain_view),
                'e_inc': torch.FloatTensor(e_inc_view),
                'sample_idx': sample_idx,
                'view_idx': view_idx
            }
        
        else:
            # 多视角模式：所有入射角作为一个样本
            sample_dir = self.sample_dirs[idx]
            
            # 加载远场散射场数据
            e_s_real = np.load(sample_dir / 'E_s_real.npy')  # (N_rec, N_inc)
            e_s_imag = np.load(sample_dir / 'E_s_imag.npy')  # (N_rec, N_inc)
            
            # 展平所有视角的数据
            e_s_input = np.concatenate([e_s_real.flatten(), e_s_imag.flatten()])  # (2*N_rec*N_inc,)
            
            # 加载总场数据
            e_tot = np.load(sample_dir / 'E_tot_full_64x64.npy')  # (2, 64, 64, N_inc)
            
            # 计算域内散射场
            e_s_domain = e_tot - self.E_inc  # (2, 64, 64, N_inc)
            
            # 标准化
            if self.normalize:
                # 为多视角模式适配标准化（这里简化处理）
                pass
            
            return {
                'e_s_far': torch.FloatTensor(e_s_input),
                'e_s_domain_gt': torch.FloatTensor(e_s_domain),
                'e_inc': torch.FloatTensor(self.E_inc),
                'sample_idx': idx
            }


class FieldSynthesisNet(nn.Module):
    """
    场合成网络
    
    输入: 单个视角的远场散射数据 E_s。
          由于数据是复数，我们将实部和虚部拼接在一起。
          输入向量维度: N_rec (实部) + N_rec (虚部) = 2*N_rec
    输出: 预测的域内散射场 E_s_domain，形状为 (2, 64, 64)，分别对应实部和虚部。
    """
    def __init__(self, input_dim=64, latent_channels=256, initial_size=4):
        super(FieldSynthesisNet, self).__init__()
        self.initial_size = initial_size
        self.latent_channels = latent_channels

        # 1. MLP: 将输入向量映射到高维潜在空间
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.ReLU(True),
            nn.Dropout(0.2),
            nn.Linear(1024, 2048),
            nn.ReLU(True),
            nn.Dropout(0.2),
            nn.Linear(2048, latent_channels * initial_size * initial_size),
            nn.ReLU(True)
        )

        # 2. Decoder: 使用转置卷积从潜在空间上采样，重建空间场分布
        self.decoder = nn.Sequential(
            # 从 (latent_channels, 4, 4) 开始
            nn.ConvTranspose2d(latent_channels, 128, kernel_size=4, stride=2, padding=1), # -> (128, 8, 8)
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1), # -> (64, 16, 16)
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1), # -> (32, 32, 32)
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.ConvTranspose2d(32, 2, kernel_size=4, stride=2, padding=1), # -> (2, 64, 64)
            # 最后一层通常不加激活函数，以允许输出为任意实数值
        )

    def forward(self, x):
        # x 的形状: (batch_size, input_dim)
        latent_vec = self.mlp(x)
        # 重新塑形以匹配解码器输入
        latent_map = latent_vec.view(-1, self.latent_channels, self.initial_size, self.initial_size)
        # 解码生成域内散射场
        e_s_domain_pred = self.decoder(latent_map)
        return e_s_domain_pred


class Trainer:
    """训练器类"""
    
    def __init__(self, model, train_loader, val_loader, device, lr=1e-3, lr_step=10):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        self.optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
        # 使用StepLR调度器：每lr_step个epoch学习率变为原来的1/10
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer, step_size=lr_step, gamma=0.1
        )
        
        self.train_losses = []
        self.val_losses = []
    

    
    def train_epoch(self):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        for batch in tqdm(self.train_loader, desc="Training"):
            e_s_far = batch['e_s_far'].to(self.device)
            e_s_domain_gt = batch['e_s_domain_gt'].to(self.device)
            
            self.optimizer.zero_grad()
            
            # 前向传播
            e_s_domain_pred = self.model(e_s_far)
            
            # 计算损失
            loss = F.mse_loss(e_s_domain_pred, e_s_domain_gt)
            
            # 反向传播
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        return total_loss / num_batches
    
    def validate(self):
        """验证"""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                e_s_far = batch['e_s_far'].to(self.device)
                e_s_domain_gt = batch['e_s_domain_gt'].to(self.device)
                
                # 前向传播
                e_s_domain_pred = self.model(e_s_far)
                
                # 计算损失
                loss = F.mse_loss(e_s_domain_pred, e_s_domain_gt)
                
                total_loss += loss.item()
                num_batches += 1
        
        return total_loss / num_batches
    
    def train(self, num_epochs):
        """训练模型"""
        best_val_loss = float('inf')
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            
            # 训练
            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)
            
            # 验证
            val_loss = self.validate()
            self.val_losses.append(val_loss)
            
            # 更新学习率（StepLR不需要传入损失值）
            self.scheduler.step()
            
            # 获取当前学习率
            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}, LR: {current_lr:.2e}")
            
            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(self.model.state_dict(), 'best_field_synthesis_model.pth')
                print(f"新的最佳模型已保存！验证损失: {val_loss:.6f}")
    
    def plot_losses(self):
        """绘制损失曲线"""
        plt.figure(figsize=(10, 6))
        plt.plot(self.train_losses, label='Train Loss')
        plt.plot(self.val_losses, label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training and Validation Losses')
        plt.legend()
        plt.grid(True)
        plt.savefig('training_losses.png', dpi=300, bbox_inches='tight')
        plt.show()


def test_model():
    """测试模型"""
    # 假设配置
    N_rec = 32  # 接收器数量
    input_dim = 2 * N_rec  # 64
    
    # 创建模型
    model = FieldSynthesisNet(input_dim=input_dim).to(device)
    
    # 测试数据
    batch_size = 4
    test_e_s = torch.randn(batch_size, input_dim).to(device)
    
    # 前向传播
    pred_e_s_domain = model(test_e_s)
    
    print(f"模型测试:")
    print(f"  输入形状: {test_e_s.shape}")
    print(f"  输出形状: {pred_e_s_domain.shape}")
    print(f"  期望输出形状: ({batch_size}, 2, 64, 64)")
    print(f"  测试通过: {pred_e_s_domain.shape == (batch_size, 2, 64, 64)}")


def main():
    """主函数"""
    # 数据路径
    data_dir = "./data/data_circle"
    
    # 检查数据目录
    if not os.path.exists(data_dir):
        print(f"数据目录不存在: {data_dir}")
        print("请先运行前向求解器生成数据")
        return
    
    # 创建数据集
    print("创建数据集...")
    dataset = EMScatteringDataset(data_dir, mode='single_view', normalize=True)
    
    if len(dataset) == 0:
        print("数据集为空，请检查数据目录")
        return
    
    # 划分训练和验证集
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4)
    
    print(f"训练集大小: {train_size}")
    print(f"验证集大小: {val_size}")
    
    # 创建模型
    input_dim = 2 * dataset.N_rec  # 远场数据的维度
    model = FieldSynthesisNet(input_dim=input_dim)
    
    print(f"模型输入维度: {input_dim}")
    print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 创建训练器
    trainer = Trainer(model, train_loader, val_loader, device, lr=1e-3)
    
    # 训练模型
    print("\n开始训练...")
    trainer.train(num_epochs=100)
    
    # 绘制损失曲线
    trainer.plot_losses()
    
    print("\n训练完成！")


if __name__ == '__main__':
    # 测试模型结构
    print("测试模型结构...")
    test_model()
    
    # 运行主程序
    print("\n" + "="*50)
    main() 