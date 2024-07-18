## Usage

```shell
## Standard PINN
python test_schrodinger.py --eq NLSE --model standard --T 1.57 --dim_h 100 --pde_bs 20000 --bd_bs 50 --init_bs 50 --nIter 60000 --cuda
```

## Parameters

- eq: 方程名称，可选 LSE, NLSE
- model: 神经网络模型，可选 standard, wkb, wkb-n
- T: 终时
- dim_h: 神经网络隐藏层宽度
- pde_bs: 方程条件的采样数
- bd_bs: 边界条件的采样数
- init_bs: 初值条件的采样数
- niter: 训练步数
- cuda: 是否使用 gpu，如果没有这个参数，则使用 cpu

## Outputs

输出放在 logs/ 目录里
