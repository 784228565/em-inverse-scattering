#!/usr/bin/env python3
"""
训练散射场精修模型
使用预训练的FieldSynthesisNet生成粗糙预测，然后训练RefinementUNet进行精修

作者: 基于您的需求设计
"""

import sys
import os
sys.path.append('.')

import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset
from tqdm import tqdm
import argparse
import matplotlib.pyplot as plt
import numpy as np

# 从项目中导入必要的模块
from field_synthesis_model import EMScatteringDataset, FieldSynthesisNet, device
from refinement_model import RefinementUNet

class RefinementTrainer:
    """精修模型训练器"""
    
    def __init__(self, coarse_model, refinement_model, train_loader, val_loader, device, lr=1e-4, lr_step=30):
        self.coarse_model = coarse_model
        self.refinement_model = refinement_model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        # 冻结粗糙模型参数
        for param in self.coarse_model.parameters():
            param.requires_grad = False
        self.coarse_model.eval()
        
        self.optimizer = optim.Adam(refinement_model.parameters(), lr=lr, weight_decay=1e-5)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=lr_step, gamma=0.1)
        
        self.train_losses = []
        self.val_losses = []
        self.coarse_val_losses = []  # 记录粗糙模型的验证损失作为对比
    
    def train_epoch(self):
        """训练一个epoch"""
        self.refinement_model.train()
        total_loss = 0
        num_batches = 0
        
        for batch in tqdm(self.train_loader, desc="Training Refinement"):
            e_s_far = batch['e_s_far'].to(self.device)
            e_s_domain_gt = batch['e_s_domain_gt'].to(self.device)
            
            # 使用粗糙模型生成初始预测
            with torch.no_grad():
                coarse_pred = self.coarse_model(e_s_far)
            
            # 训练精修模型
            self.optimizer.zero_grad()
            refined_pred = self.refinement_model(coarse_pred)
            loss = F.mse_loss(refined_pred, e_s_domain_gt)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        return total_loss / num_batches
    
    def validate(self):
        """验证"""
        self.refinement_model.eval()
        total_refined_loss = 0
        total_coarse_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validating Refinement"):
                e_s_far = batch['e_s_far'].to(self.device)
                e_s_domain_gt = batch['e_s_domain_gt'].to(self.device)
                
                # 粗糙预测
                coarse_pred = self.coarse_model(e_s_far)
                coarse_loss = F.mse_loss(coarse_pred, e_s_domain_gt)
                
                # 精修预测
                refined_pred = self.refinement_model(coarse_pred)
                refined_loss = F.mse_loss(refined_pred, e_s_domain_gt)
                
                total_coarse_loss += coarse_loss.item()
                total_refined_loss += refined_loss.item()
                num_batches += 1
        
        avg_coarse_loss = total_coarse_loss / num_batches
        avg_refined_loss = total_refined_loss / num_batches
        
        return avg_refined_loss, avg_coarse_loss
    
    def train(self, num_epochs):
        """训练模型"""
        best_val_loss = float('inf')
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            
            # 训练
            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)
            
            # 验证
            val_loss, coarse_val_loss = self.validate()
            self.val_losses.append(val_loss)
            self.coarse_val_losses.append(coarse_val_loss)
            
            # 更新学习率
            self.scheduler.step()
            
            # 获取当前学习率
            current_lr = self.optimizer.param_groups[0]['lr']
            improvement = (coarse_val_loss - val_loss) / coarse_val_loss * 100
            
            print(f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}, "
                  f"Coarse Val Loss: {coarse_val_loss:.6f}, LR: {current_lr:.2e}")
            print(f"精修改进: {improvement:.2f}%")
            
            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(self.refinement_model.state_dict(), 'best_refinement_model.pth')
                print(f"✅ 新的最佳精修模型已保存！验证损失: {val_loss:.6f}")
    
    def plot_losses(self):
        """绘制损失曲线"""
        plt.figure(figsize=(12, 8))
        
        # 上图：训练和验证损失
        plt.subplot(2, 1, 1)
        plt.plot(self.train_losses, label='Refinement Train Loss', color='blue')
        plt.plot(self.val_losses, label='Refinement Val Loss', color='red')
        plt.plot(self.coarse_val_losses, label='Coarse Val Loss', color='green', linestyle='--')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training and Validation Losses')
        plt.legend()
        plt.grid(True)
        
        # 下图：改进程度
        plt.subplot(2, 1, 2)
        improvements = [(coarse - refined) / coarse * 100 
                       for coarse, refined in zip(self.coarse_val_losses, self.val_losses)]
        plt.plot(improvements, label='Refinement Improvement (%)', color='purple')
        plt.xlabel('Epoch')
        plt.ylabel('Improvement (%)')
        plt.title('Refinement Improvement Over Coarse Model')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig('refinement_training_losses.png', dpi=300, bbox_inches='tight')
        plt.show()


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='训练散射场精修模型')
    parser.add_argument('--train_dirs', type=str, nargs='+', 
                       default=['data/circle_dataset', 'data/rectangle_dataset', 'data/triangle_dataset', 'data/mixed_dataset'],
                       help='训练数据目录列表')
    parser.add_argument('--val_dir', type=str, default='data/rectangle_test_dataset',
                       help='验证数据目录路径')
    parser.add_argument('--coarse_model_path', type=str, default='best_field_synthesis_model.pth',
                       help='预训练粗糙模型路径')
    parser.add_argument('--epochs', type=int, default=100,
                       help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=64,
                       help='批大小')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='学习率')
    parser.add_argument('--lr_step', type=int, default=15,
                       help='学习率衰减步长')
    
    args = parser.parse_args()
    
    print("散射场精修模型训练")
    print(f"使用设备: {device}")
    print("=" * 50)
    
    # 检查预训练模型是否存在
    if not os.path.exists(args.coarse_model_path):
        print(f"❌ 预训练模型不存在: {args.coarse_model_path}")
        print("请先运行 train_model.py 训练基础模型")
        return
    
    # 检查数据目录
    print("检查数据目录...")
    train_dirs = [os.path.join('.', d) for d in args.train_dirs]
    val_dir = os.path.join('.', args.val_dir)
    
    for train_dir in train_dirs:
        if not os.path.exists(train_dir):
            print(f"❌ 训练数据目录不存在: {train_dir}")
            return
    
    if not os.path.exists(val_dir):
        print(f"❌ 验证数据目录不存在: {val_dir}")
        return
    
    # 创建训练数据集
    print("创建训练数据集...")
    train_datasets = []
    total_train_samples = 0
    
    for train_dir in train_dirs:
        print(f"  加载数据: {os.path.basename(train_dir)}")
        dataset = EMScatteringDataset(train_dir, mode='single_view', normalize=True)
        if len(dataset) > 0:
            train_datasets.append(dataset)
            total_train_samples += len(dataset)
            print(f"    样本数: {len(dataset)}")
        else:
            print(f"    ⚠️ 数据集为空，跳过")
    
    if not train_datasets:
        print("❌ 没有找到有效的训练数据")
        return
    
    # 合并训练数据集
    if len(train_datasets) == 1:
        train_dataset = train_datasets[0]
    else:
        train_dataset = ConcatDataset(train_datasets)
    
    print(f"✅ 训练数据集创建成功，总计 {total_train_samples} 个样本")
    
    # 创建验证数据集
    print("创建验证数据集...")
    val_dataset = EMScatteringDataset(val_dir, mode='single_view', normalize=True)
    
    if len(val_dataset) == 0:
        print("❌ 验证数据集为空")
        return
    
    print(f"✅ 验证数据集创建成功，包含 {len(val_dataset)} 个样本")
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=4,
        pin_memory=True if device.type == 'cuda' else False,
        drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=2,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    print(f"训练集大小: {total_train_samples}")
    print(f"验证集大小: {len(val_dataset)}")
    print(f"批大小: {args.batch_size}")
    print(f"训练批次数: {len(train_loader)}")
    print(f"验证批次数: {len(val_loader)}")
    
    # 加载预训练的粗糙模型
    print("加载预训练的 FieldSynthesisNet 模型...")
    input_dim = 2 * train_datasets[0].N_rec  # 远场数据的维度
    coarse_model = FieldSynthesisNet(input_dim=input_dim).to(device)
    coarse_model.load_state_dict(torch.load(args.coarse_model_path))
    print(f"✅ 粗糙预测模型加载成功，输入维度: {input_dim}")
    
    # 创建精修模型
    refinement_model = RefinementUNet(n_channels=2, n_classes=2)
    
    print(f"\n模型信息:")
    print(f"  - 粗糙模型参数数量: {sum(p.numel() for p in coarse_model.parameters()):,}")
    print(f"  - 精修模型参数数量: {sum(p.numel() for p in refinement_model.parameters()):,}")
    
    # 创建训练器
    trainer = RefinementTrainer(
        coarse_model, refinement_model, train_loader, val_loader, 
        device, lr=args.lr, lr_step=args.lr_step
    )
    
    # 开始训练
    print(f"\n开始训练 {args.epochs} 个epoch...")
    print("=" * 50)
    
    try:
        trainer.train(num_epochs=args.epochs)
        
        # 绘制损失曲线
        trainer.plot_losses()
        
        print("\n" + "=" * 50)
        print("精修模型训练完成！")
        print(f"最佳精修模型已保存为: best_refinement_model.pth")
        print(f"损失曲线已保存为: refinement_training_losses.png")
        
        # 显示最终性能
        final_train_loss = trainer.train_losses[-1] if trainer.train_losses else float('inf')
        final_val_loss = trainer.val_losses[-1] if trainer.val_losses else float('inf')
        final_coarse_loss = trainer.coarse_val_losses[-1] if trainer.coarse_val_losses else float('inf')
        
        print(f"\n最终性能:")
        print(f"  - 精修训练损失: {final_train_loss:.6f}")
        print(f"  - 精修验证损失: {final_val_loss:.6f}")
        print(f"  - 粗糙验证损失: {final_coarse_loss:.6f}")
        
        # 计算改进程度
        if final_coarse_loss > 0:
            improvement = (final_coarse_loss - final_val_loss) / final_coarse_loss * 100
            print(f"  - 精修改进程度: {improvement:.2f}%")
        
        # 计算验证损失改进
        if len(trainer.val_losses) > 1:
            initial_val_loss = trainer.val_losses[0]
            val_improvement = (initial_val_loss - final_val_loss) / initial_val_loss * 100
            print(f"  - 精修验证损失改进: {val_improvement:.1f}%")
        
    except KeyboardInterrupt:
        print("\n训练被用户中断")
    except Exception as e:
        print(f"\n训练过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


def quick_test():
    """快速测试精修模型"""
    print("精修模型快速测试")
    print("=" * 30)
    
    # 检查预训练模型
    if not os.path.exists('best_field_synthesis_model.pth'):
        print("❌ 需要先训练基础模型")
        return
    
    # 检查数据目录
    base_dir = '.'
    possible_dirs = [
        'data/circle_dataset',
        'data/rectangle_dataset', 
        'data/triangle_dataset',
        'data/mixed_dataset',
        'data/rectangle_test_dataset'
    ]
    
    available_dirs = []
    for d in possible_dirs:
        full_path = os.path.join(base_dir, d)
        if os.path.exists(full_path):
            dataset = EMScatteringDataset(full_path, mode='single_view', normalize=True)
            if len(dataset) > 0:
                available_dirs.append(full_path)
                print(f"✅ 找到数据: {d} ({len(dataset)} 样本)")
    
    if len(available_dirs) < 2:
        print("❌ 需要至少2个数据目录进行测试")
        return
    
    # 使用前面的目录作为训练，最后一个作为验证
    train_dirs = available_dirs[:-1]
    val_dir = available_dirs[-1]
    
    # 创建数据集
    train_datasets = []
    for train_dir in train_dirs:
        dataset = EMScatteringDataset(train_dir, mode='single_view', normalize=True)
        train_datasets.append(dataset)
    
    train_dataset = ConcatDataset(train_datasets) if len(train_datasets) > 1 else train_datasets[0]
    val_dataset = EMScatteringDataset(val_dir, mode='single_view', normalize=True)
    
    # 小批量测试
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
    
    # 加载粗糙模型
    input_dim = 2 * train_datasets[0].N_rec
    coarse_model = FieldSynthesisNet(input_dim=input_dim).to(device)
    coarse_model.load_state_dict(torch.load('best_field_synthesis_model.pth'))
    
    # 创建精修模型
    refinement_model = RefinementUNet(n_channels=2, n_classes=2)
    
    # 快速训练
    trainer = RefinementTrainer(coarse_model, refinement_model, train_loader, val_loader, device, lr=1e-4, lr_step=10)
    
    print("运行3个epoch的快速测试...")
    trainer.train(num_epochs=3)
    
    print("✅ 精修模型快速测试完成！")


if __name__ == '__main__':
    import sys
    
    main() 