#!/usr/bin/env python3
"""
训练电流分布预测模型
第二阶段：基于总场预测电流分布的U-Net模型训练
"""

import sys
import os
sys.path.append('.')

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, ConcatDataset
from current_prediction_model import CurrentPredictionDataset, UNet, CurrentPredictionTrainer, device
import argparse

def compute_combined_normalization_stats(datasets):
    """从多个数据集计算合并的标准化统计量"""
    all_e_tot = []
    all_j = []
    
    print("计算合并数据集的标准化统计量...")
    
    for dataset in datasets:
        # 从每个数据集收集少量样本用于统计计算
        sample_dirs = dataset.sample_dirs[:min(20, len(dataset.sample_dirs))]
        
        for sample_dir in sample_dirs:
            e_tot = np.load(sample_dir / 'E_tot_full_64x64.npy')
            j = np.load(sample_dir / 'J_full_64x64.npy')
            
            if dataset.mode == 'single_view':
                for view_idx in range(dataset.N_inc):
                    e_tot_view = e_tot[:, :, :, view_idx]
                    j_view = j[:, :, :, view_idx]
                    all_e_tot.append(e_tot_view)
                    all_j.append(j_view)
            else:
                all_e_tot.append(e_tot)
                all_j.append(j)
    
    all_e_tot = np.array(all_e_tot)
    all_j = np.array(all_j)
    
    # 计算全局统计量
    e_tot_mean = np.mean(all_e_tot)
    e_tot_std = np.std(all_e_tot) + 1e-8
    j_mean = np.mean(all_j)
    j_std = np.std(all_j) + 1e-8
    
    stats = {
        'e_tot_mean': e_tot_mean,
        'e_tot_std': e_tot_std,
        'j_mean': j_mean,
        'j_std': j_std
    }
    
    print(f"合并标准化参数:")
    print(f"  总场: mean={e_tot_mean:.2e}, std={e_tot_std:.2e}")
    print(f"  电流: mean={j_mean:.2e}, std={j_std:.2e}")
    
    return stats

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='训练电流分布预测模型')
    parser.add_argument('--train_dirs', type=str, nargs='+', 
                       default=['data/circle_dataset', 'data/rectangle_dataset', 'data/triangle_dataset'],
                       help='训练数据目录列表')
    parser.add_argument('--val_dir', type=str, default='data/rectangle_test_dataset',
                       help='验证数据目录路径')
    parser.add_argument('--epochs', type=int, default=50,
                       help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=128,
                       help='批大小')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='学习率')
    
    args = parser.parse_args()
    
    print("电流分布预测模型训练")
    print(f"使用设备: {device}")
    print("=" * 50)
    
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
    
    # 第一步：创建临时数据集用于计算标准化统计量
    print("创建临时训练数据集用于计算标准化统计量...")
    temp_train_datasets = []
    
    for train_dir in train_dirs:
        print(f"  加载数据: {os.path.basename(train_dir)}")
        dataset = CurrentPredictionDataset(train_dir, mode='single_view', normalize=False)  # 先不标准化
        if len(dataset) > 0:
            temp_train_datasets.append(dataset)
            print(f"    样本数: {len(dataset)}")
        else:
            print(f"    ⚠️ 数据集为空，跳过")
    
    if not temp_train_datasets:
        print("❌ 没有找到有效的训练数据")
        return
    
    # 计算合并的标准化统计量
    norm_stats = compute_combined_normalization_stats(temp_train_datasets)
    
    # 第二步：使用统一的标准化统计量重新创建训练数据集
    print("使用统一标准化统计量重新创建训练数据集...")
    train_datasets = []
    total_train_samples = 0
    
    for train_dir in train_dirs:
        dataset = CurrentPredictionDataset(train_dir, mode='single_view', normalize=True, norm_stats=norm_stats)
        if len(dataset) > 0:
            train_datasets.append(dataset)
            total_train_samples += len(dataset)
    
    # 合并训练数据集
    if len(train_datasets) == 1:
        train_dataset = train_datasets[0]
    else:
        train_dataset = ConcatDataset(train_datasets)
    
    print(f"✅ 训练数据集创建成功，总计 {total_train_samples} 个样本")
    
    # 创建验证数据集（使用训练集的标准化统计量）
    print("创建验证数据集...")
    val_dataset = CurrentPredictionDataset(val_dir, mode='single_view', normalize=True, norm_stats=norm_stats)
    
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
        drop_last=True  # 避免最后一个batch太小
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
    
    # 创建模型
    model = UNet()
    
    print(f"\n模型信息:")
    print(f"  - 输入维度: (2, 64, 64) - 总场实部和虚部")
    print(f"  - 输出维度: (2, 64, 64) - 电流分布实部和虚部")
    print(f"  - 参数数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 保存标准化统计量
    print("保存标准化统计量...")
    import json
    with open('normalization_stats.json', 'w') as f:
        # 转换numpy类型为Python原生类型
        stats_to_save = {}
        for key, value in norm_stats.items():
            if hasattr(value, 'item'):
                stats_to_save[key] = value.item()
            else:
                stats_to_save[key] = float(value)
        json.dump(stats_to_save, f, indent=2)
    print("✅ 标准化统计量已保存到 normalization_stats.json")
    
    # 创建训练器
    trainer = CurrentPredictionTrainer(model, train_loader, val_loader, device, lr=args.lr)
    
    # 学习率衰退策略：每20个epoch衰减为之前的1/10
    def lr_scheduler(epoch):
        """学习率衰退函数"""
        decay_factor = 0.1 ** (epoch // 20)
        return decay_factor
    
    # 开始训练
    print(f"\n开始训练 {args.epochs} 个epoch...")
    print(f"学习率衰退策略: 每20个epoch衰减为之前的1/10")
    print(f"初始学习率: {args.lr}")
    print("=" * 50)
    
    try:
        # 训练过程中应用学习率衰退
        for epoch in range(args.epochs):
            # 计算当前epoch的学习率
            current_lr = args.lr * lr_scheduler(epoch)
            
            # 更新优化器学习率
            for param_group in trainer.optimizer.param_groups:
                param_group['lr'] = current_lr
            
            print(f"Epoch {epoch+1}/{args.epochs}, 学习率: {current_lr:.2e}")
            
            # 训练一个epoch
            trainer.train_epoch()
            
            # 验证
            val_loss = trainer.validate_epoch()
            
            # 保存最佳模型
            if val_loss < trainer.best_val_loss:
                trainer.best_val_loss = val_loss
                trainer.save_best_model()
            
            # 打印进度
            print(f"  Epoch {epoch+1} 完成 - 训练损失: {trainer.train_losses[-1]:.6f}, 验证损失: {val_loss:.6f}")
            
            # 每10个epoch显示学习率信息
            if (epoch + 1) % 10 == 0:
                print(f"  📊 当前学习率: {current_lr:.2e}")
        
        # 绘制损失曲线
        trainer.plot_losses()
        
        print("\n" + "=" * 50)
        print("训练完成！")
        print(f"最佳模型已保存为: best_current_prediction_model.pth")
        print(f"损失曲线已保存为: current_prediction_losses.png")
        
        # 显示最终性能
        final_train_loss = trainer.train_losses[-1] if trainer.train_losses else float('inf')
        final_val_loss = trainer.val_losses[-1] if trainer.val_losses else float('inf')
        
        print(f"\n最终性能:")
        print(f"  - 训练损失: {final_train_loss:.6f}")
        print(f"  - 验证损失: {final_val_loss:.6f}")
        
        # 计算改进程度
        if len(trainer.val_losses) > 1:
            initial_val_loss = trainer.val_losses[0]
            improvement = (initial_val_loss - final_val_loss) / initial_val_loss * 100
            print(f"  - 验证损失改进: {improvement:.1f}%")
        
        # 数据集信息汇总
        print(f"\n数据集信息汇总:")
        print(f"  训练数据来源:")
        for i, train_dir in enumerate(args.train_dirs):
            if i < len(train_datasets):
                print(f"    - {train_dir}: {len(train_datasets[i])} 样本")
        print(f"  验证数据来源: {args.val_dir}: {len(val_dataset)} 样本")
        
    except KeyboardInterrupt:
        print("\n训练被用户中断")
    except Exception as e:
        print(f"\n训练过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

def quick_test():
    """快速测试模式"""
    print("电流分布预测快速测试模式")
    print("=" * 30)
    
    # 检查是否有可用的数据目录
    base_dir = '.'
    possible_dirs = [
        'data/circle_dataset',
        'data/rectangle_dataset', 
        'data/triangle_dataset',
        'data/rectangle_test_dataset'
    ]
    
    available_dirs = []
    for d in possible_dirs:
        full_path = os.path.join(base_dir, d)
        if os.path.exists(full_path):
            dataset = CurrentPredictionDataset(full_path, mode='single_view', normalize=True)
            if len(dataset) > 0:
                available_dirs.append(full_path)
                print(f"✅ 找到数据: {d} ({len(dataset)} 样本)")
    
    if len(available_dirs) < 2:
        print("❌ 需要至少2个数据目录进行测试")
        print("可用目录:")
        for d in available_dirs:
            print(f"  - {d}")
        return
    
    # 使用前面的目录作为训练，最后一个作为验证
    train_dirs = available_dirs[:-1]
    val_dir = available_dirs[-1]
    
    # 创建训练数据集
    train_datasets = []
    for train_dir in train_dirs:
        dataset = CurrentPredictionDataset(train_dir, mode='single_view', normalize=True)
        train_datasets.append(dataset)
    
    train_dataset = ConcatDataset(train_datasets) if len(train_datasets) > 1 else train_datasets[0]
    val_dataset = CurrentPredictionDataset(val_dir, mode='single_view', normalize=True)
    
    # 小批量测试
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)
    
    # 创建模型
    model = UNet()
    
    # 快速训练
    trainer = CurrentPredictionTrainer(model, train_loader, val_loader, device, lr=1e-3)
    
    print("运行5个epoch的快速测试...")
    print("学习率衰退策略: 每20个epoch衰减为之前的1/10")
    
    # 快速测试模式下的学习率衰退
    for epoch in range(5):
        current_lr = 1e-3 * (0.1 ** (epoch // 20))  # 5个epoch内学习率不变
        
        # 更新优化器学习率
        for param_group in trainer.optimizer.param_groups:
            param_group['lr'] = current_lr
        
        print(f"Epoch {epoch+1}/5, 学习率: {current_lr:.2e}")
        
        # 训练一个epoch
        trainer.train_epoch()
        
        # 验证
        val_loss = trainer.validate_epoch()
        
        # 保存最佳模型
        if val_loss < trainer.best_val_loss:
            trainer.best_val_loss = val_loss
            trainer.save_best_model()
        
        print(f"  Epoch {epoch+1} 完成 - 训练损失: {trainer.train_losses[-1]:.6f}, 验证损失: {val_loss:.6f}")
    
    print("✅ 快速测试完成！")

if __name__ == '__main__':
        main() 