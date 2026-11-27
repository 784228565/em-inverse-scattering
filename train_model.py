#!/usr/bin/env python3
"""
训练电磁逆散射机器学习模型
演示如何使用FieldSynthesisNet进行训练
"""

import sys
import os
sys.path.append('.')

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, ConcatDataset
from field_synthesis_model import EMScatteringDataset, FieldSynthesisNet, Trainer, device
import argparse

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='训练电磁逆散射模型')
    parser.add_argument('--train_dirs', type=str, nargs='+', 
                       default=['data/circle_dataset', 'data/rectangle_dataset', 'data/triangle_dataset'],
                       help='训练数据目录列表')
    parser.add_argument('--val_dir', type=str, default='data/rectangle_test_dataset',
                       help='验证数据目录路径')
    parser.add_argument('--epochs', type=int, default=50,
                       help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=128,
                       help='批大小')
    parser.add_argument('--lr', type=float, default=1e-3,
                       help='学习率')
    parser.add_argument('--lr_step', type=int, default=20,
                       help='学习率衰减步长（每多少个epoch学习率变为原来的1/10）')
    
    args = parser.parse_args()
    
    print("电磁逆散射模型训练")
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
    print(f"学习率衰减策略: 每{args.lr_step}个epoch学习率变为原来的1/10")
    
    # 获取输入维度（从第一个数据集获取）
    input_dim = 2 * train_datasets[0].N_rec  # 远场数据的维度
    
    # 创建模型
    model = FieldSynthesisNet(input_dim=input_dim)
    
    print(f"\n模型信息:")
    print(f"  - 输入维度: {input_dim}")
    print(f"  - 参数数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 创建训练器
    trainer = Trainer(model, train_loader, val_loader, device, lr=args.lr, lr_step=args.lr_step)
    
    # 开始训练
    print(f"\n开始训练 {args.epochs} 个epoch...")
    print("=" * 50)
    
    try:
        trainer.train(num_epochs=args.epochs)
        
        # 绘制损失曲线
        trainer.plot_losses()
        
        print("\n" + "=" * 50)
        print("训练完成！")
        print(f"最佳模型已保存为: best_field_synthesis_model.pth")
        print(f"损失曲线已保存为: training_losses.png")
        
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
    print("快速测试模式")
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
            dataset = EMScatteringDataset(full_path, mode='single_view', normalize=True)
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
        dataset = EMScatteringDataset(train_dir, mode='single_view', normalize=True)
        train_datasets.append(dataset)
    
    train_dataset = ConcatDataset(train_datasets) if len(train_datasets) > 1 else train_datasets[0]
    val_dataset = EMScatteringDataset(val_dir, mode='single_view', normalize=True)
    
    # 小批量测试
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)
    
    # 创建模型
    input_dim = 2 * train_datasets[0].N_rec
    model = FieldSynthesisNet(input_dim=input_dim)
    
    # 快速训练
    trainer = Trainer(model, train_loader, val_loader, device, lr=1e-3, lr_step=20)
    
    print("运行5个epoch的快速测试...")
    trainer.train(num_epochs=5)
    
    print("✅ 快速测试完成！")

if __name__ == '__main__':
    
        main() 