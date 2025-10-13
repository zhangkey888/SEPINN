# 二阶段训练功能说明

## 概述

这个扩展的PINN训练器实现了二阶段训练功能：
- **第一阶段**：标准PINN训练
- **第二阶段**：WKB-GN（Wentzel-Kramers-Brillouin with Gauss-Newton）训练

## 主要特性

1. **参数保持**：第一阶段训练完成后，网络参数保持不变
2. **WKB-GN集成**：第二阶段使用WKB-GN方法继续训练
3. **灵活控制**：支持分步训练和统一训练两种模式
4. **参数管理**：自动保存和恢复第一阶段参数

## 使用方法

### 1. 统一训练接口（推荐）

```python
from solvers.pinn.trainer import PINN
from models.continuous_time import WKB_gN

# 创建训练器
pinn = PINN(eqn, model, loss_handler, T=1.0, lr=1e-3)

# 二阶段训练
training_history = pinn.train_two_stage(
    stage1_iter=1000,      # 第一阶段迭代次数
    stage2_iter=2000,      # 第二阶段迭代次数
    inner_bs=200,          # 内部点批次大小
    bd_bs=100,             # 边界点批次大小
    init_bs=100,           # 初始点批次大小
    print_interval=100,    # 打印间隔
    stage1_lr_decay=[750], # 第一阶段学习率衰减步数
    stage2_lr_decay=[1500], # 第二阶段学习率衰减步数
    fit_M_interval=200,    # M拟合间隔
    fit_M_samples=1000,    # M拟合样本数
    hamiltonian_fn=your_hamiltonian_fn
)
```

### 2. 分步训练（更灵活）

```python
# 第一阶段训练
stage1_history = pinn.train_stage1(
    n_iter=1000,
    inner_bs=200,
    bd_bs=100,
    init_bs=100,
    print_interval=100,
    lr_decay_steps=[750]
)

# 第二阶段训练
stage2_history = pinn.train_stage2_wkb_gn(
    n_iter=2000,
    inner_bs=200,
    bd_bs=100,
    init_bs=100,
    print_interval=100,
    lr_decay_steps=[1500],
    fit_M_interval=200,
    fit_M_samples=1000,
    hamiltonian_fn=your_hamiltonian_fn
)
```

### 3. 参数管理

```python
# 重置到第一阶段结束状态
pinn.reset_to_stage1()

# 加载第一阶段参数
pinn.load_stage1_params()
```

## 模型要求

第二阶段训练需要模型支持WKB-GN方法，请使用 `WKB_gN` 模型：

```python
from models.continuous_time import WKB_gN

model = WKB_gN(
    dim_in=2,
    dim_hidden=50,
    dim_out=2,
    epsilon=0.1,
    x0=0.0,
    x1=1.0,
    T=1.0,
    hamiltonian_fn=your_hamiltonian_fn
)
```

## 哈密顿函数

需要提供哈密顿函数来计算WKB-GN所需的哈密顿量：

```python
def hamiltonian_fn(t, model, sample_size=100):
    """
    计算哈密顿量的函数
    Args:
        t: 时间张量
        model: 模型实例
        sample_size: 采样大小
    Returns:
        哈密顿量张量
    """
    x = torch.rand(sample_size, 1).to(t.device) * (model.x1 - model.x0) + model.x0
    t_expanded = t.expand(sample_size, 1)
    
    with torch.no_grad():
        u = model(x, t_expanded)
        hamiltonian = torch.mean(torch.sum(u**2, dim=1))
    
    return hamiltonian
```

## 参数说明

### 训练参数
- `stage1_iter/stage2_iter`: 各阶段迭代次数
- `inner_bs/bd_bs/init_bs`: 各种采样点的批次大小
- `print_interval`: 打印进度信息的间隔
- `lr_decay_steps`: 学习率衰减的迭代步数列表

### WKB-GN参数
- `fit_M_interval`: 重新拟合M矩阵的间隔
- `fit_M_samples`: M矩阵拟合使用的样本数
- `hamiltonian_fn`: 哈密顿函数

## 输出

训练方法返回损失历史字典：

```python
{
    'stage1': {
        'total': [...],      # 总损失历史
        'pde': [...],        # PDE损失历史
        'boundary': [...],   # 边界损失历史
        'initial': [...]     # 初始条件损失历史
    },
    'stage2': {
        'total': [...],      # 总损失历史
        'pde': [...],        # PDE损失历史
        'boundary': [...],   # 边界损失历史
        'initial': [...],    # 初始条件损失历史
        'grad_norm': [...]   # 梯度范数历史
    }
}
```

## 注意事项

1. 必须先完成第一阶段训练才能进行第二阶段训练
2. 第二阶段需要模型支持 `fit_M` 方法
3. 哈密顿函数需要根据具体问题正确实现
4. 建议根据问题特点调整批次大小和迭代次数
