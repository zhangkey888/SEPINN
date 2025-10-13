#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
二阶段训练示例代码
演示如何使用扩展的PINN类进行二阶段训练：
第一阶段：标准训练
第二阶段：在第一阶段参数基础上使用WKB-GN方法继续训练
"""

import torch
import numpy as np
import os
from models.continuous_time import WKB_gN
from equations.schrodinger import Schrodinger
from solvers.baseloss import SchrodingerLoss
from solvers.pinn.trainer import PINN

def hamiltonian_fn(t, model, sample_size=100):
    """
    哈密顿函数示例
    """
    x = torch.rand(sample_size, 1).to(t.device) * (model.x1 - model.x0) + model.x0
    t_expanded = t.expand(sample_size, 1)
    
    # 计算哈密顿量（这里是一个简化的示例）
    with torch.no_grad():
        u = model(x, t_expanded)
        # 简化的哈密顿量计算
        hamiltonian = torch.mean(torch.sum(u**2, dim=1))
    
    return hamiltonian

def main():
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 创建方程和模型
    eqn = Schrodinger(epsilon=0.1, x0=0.0, x1=1.0)
    model = WKB_gN(
        dim_in=2, 
        dim_hidden=50, 
        dim_out=2, 
        epsilon=0.1, 
        x0=0.0, 
        x1=1.0, 
        T=1.0,
        hamiltonian_fn=hamiltonian_fn
    ).to(device)
    
    # 创建损失处理器
    loss_handler = SchrodingerLoss(eqn, model, T=1.0)
    
    # 创建PINN训练器
    pinn = PINN(
        eqn=eqn,
        model=model,
        loss_handler=loss_handler,
        T=1.0,
        lr=1e-3,
        cuda=torch.cuda.is_available(),
        gpu_id=0
    )
    
    print("=" * 60)
    print("开始二阶段训练示例")
    print("=" * 60)
    
    # 方法1：使用统一的二阶段训练接口
    print("\n方法1：使用统一的二阶段训练接口")
    print("第二阶段将在第一阶段训练好的参数基础上继续优化")
    print("-" * 40)
    
    training_history = pinn.train_two_stage(
        stage1_iter=1000,      # 第一阶段训练1000次
        stage2_iter=2000,      # 第二阶段训练2000次
        inner_bs=200,          # 内部点批次大小
        bd_bs=100,             # 边界点批次大小
        init_bs=100,           # 初始点批次大小
        print_interval=100,    # 每100次迭代打印一次
        stage1_lr_decay=[750], # 第一阶段在第750次迭代时学习率衰减
        stage2_lr_decay=[1500], # 第二阶段在第1500次迭代时学习率衰减
        fit_M_interval=200,    # 每200次迭代重新拟合M
        fit_M_samples=1000,    # M拟合使用1000个样本
        hamiltonian_fn=hamiltonian_fn,
        save_params=True
    )
    
    print("\n训练完成！")
    print(f"第一阶段最终损失: {training_history['stage1']['total'][-1]:.4e}")
    print(f"第二阶段最终损失: {training_history['stage2']['total'][-1]:.4e}")
    
    # 方法2：分步进行训练（更灵活的控制）
    print("\n" + "=" * 60)
    print("方法2：分步进行训练")
    print("第二阶段将在第一阶段训练好的参数基础上继续优化")
    print("-" * 40)
    
    # 重新创建训练器进行演示
    pinn2 = PINN(
        eqn=eqn,
        model=WKB_gN(
            dim_in=2, dim_hidden=50, dim_out=2, epsilon=0.1, 
            x0=0.0, x1=1.0, T=1.0, hamiltonian_fn=hamiltonian_fn
        ).to(device),
        loss_handler=SchrodingerLoss(eqn, model, T=1.0),
        T=1.0, lr=1e-3, cuda=torch.cuda.is_available(), gpu_id=0
    )
    
    # 第一阶段训练
    print("进行第一阶段训练...")
    stage1_history = pinn2.train_stage1(
        n_iter=500,
        inner_bs=200,
        bd_bs=100,
        init_bs=100,
        print_interval=50,
        lr_decay_steps=[375]
    )
    
    # 可以在这里进行一些中间处理，比如保存模型、可视化等
    print("第一阶段完成，可以进行中间处理...")
    
    # 第二阶段训练
    print("进行第二阶段训练...")
    stage2_history = pinn2.train_stage2_wkb_gn(
        n_iter=1000,
        inner_bs=200,
        bd_bs=100,
        init_bs=100,
        print_interval=50,
        lr_decay_steps=[750],
        fit_M_interval=100,
        fit_M_samples=1000,
        hamiltonian_fn=hamiltonian_fn
    )
    
    print("\n分步训练完成！")
    print(f"第一阶段最终损失: {stage1_history['total'][-1]:.4e}")
    print(f"第二阶段最终损失: {stage2_history['total'][-1]:.4e}")
    
    # 演示参数重置功能
    print("\n" + "=" * 60)
    print("演示参数重置功能")
    print("-" * 40)
    
    # 重置到第一阶段结束状态
    pinn2.reset_to_stage1()
    print("已重置到第一阶段结束状态")
    
    # 可以重新进行第二阶段训练
    print("重新进行第二阶段训练...")
    stage2_history_2 = pinn2.train_stage2_wkb_gn(
        n_iter=500,
        inner_bs=200,
        bd_bs=100,
        init_bs=100,
        print_interval=50,
        fit_M_interval=100,
        fit_M_samples=1000,
        hamiltonian_fn=hamiltonian_fn
    )
    
    print(f"重新训练的第二阶段最终损失: {stage2_history_2['total'][-1]:.4e}")
    
    print("\n" + "=" * 60)
    print("二阶段训练示例完成！")
    print("=" * 60)

if __name__ == "__main__":
    main()
