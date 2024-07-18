## Usage

```shell
## Standard PINN for LSE
python test_schrodinger.py --eq LSE --eps 0.0256 --model standard --T 1.0 --dim_h 100 --pde_bs 20000 --bd_bs 50 --init_bs 50 --nIter 60000 --cuda

## WKB-n for LSE
python test_schrodinger.py --eq LSE --eps 0.0256 --model wkb-n --T 1.0 --dim_h 20 --pde_bs 2000 --bd_bs 50 --init_bs 50 --nIter 60000 --cuda

## Standard PINN for NLSE
python test_schrodinger.py --eq NLSE --model standard --T 1.57 --dim_h 100 --pde_bs 20000 --bd_bs 50 --init_bs 50 --nIter 60000 --cuda

## WKB-n for NLSE
python test_schrodinger.py --eq NLSE --model wkb-n --T 1.57 --dim_h 20 --pde_bs 2000 --bd_bs 50 --init_bs 50 --nIter 60000 --cuda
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

## Results

- LSE:

  $$
  \begin{aligned}
  	i \partial_{t} \psi + \frac{\epsilon^{2}}{2} \partial_{xx} \psi - v(x) \psi = 0
  \end{aligned}
  $$
- NLSE:

  $$
  \begin{aligned}
  	i \partial_{t} \psi + \frac{1}{2} \partial_{xx} \psi - |\psi|^{2} \psi = 0
  \end{aligned}
  $$

| LSE        | Standard PINN                                                         | WKB-n                                                            |
| ---------- | :---------------------------------------------------------------------: | :----------------------------------------------------------------: |
| dim_h | 100 | 20 |
| pde_bs | 20000 | 2000 |
| bd_bs | 50 | 50 |
| init_bs | 50 | 50 |
| training steps | 60000 | 60000 |
| learning rate | 1e-3 | 1e-3 |
| Density    | ![图片](misc/lse-density-0.0256-standard-100-1.0-20000-50-50-60000.png) | ![图片](misc/lse-density-0.0256-wkb_n-20-1.0-2000-50-50-60000.png) |
| Mass       | ![图片](misc/lse-mass-0.0256-standard-100-1.0-20000-50-50-60000.png) | ![图片](misc/lse-mass-0.0256-wkb_n-20-1.0-2000-50-50-60000.png) |
| Num. Real | ![图片](misc/lse-ur-0.0256-standard-100-1.0-20000-50-50-60000.png) | ![图片](misc/lse-ur-0.0256-wkb_n-20-1.0-2000-50-50-60000.png) |
| Num. Imag. | ![图片](misc/lse-ui-0.0256-standard-100-1.0-20000-50-50-60000.png) | ![图片](misc/lse-ui-0.0256-wkb_n-20-1.0-2000-50-50-60000.png) |

| NLSE        | Standard PINN                                                         | WKB-n                                                            |
| ---------- | :---------------------------------------------------------------------: | :----------------------------------------------------------------: |
| dim_h | 100 | 20 |
| pde_bs | 20000 | 2000 |
| bd_bs | 50 | 50 |
| init_bs | 50 | 50 |
| training steps | 60000 | 60000 |
| learning rate | 1e-3 | 1e-3 |
| Density    | ![图片](misc/nlse-density-standard-100-1.57-20000-50-50-60000.png) | ![图片](misc/nlse-density-wkb_n-20-1.57-2000-50-50-60000.png) |
| Mass       | ![图片](misc/nlse-mass-standard-100-1.57-20000-50-50-60000.png) | ![图片](misc/nlse-mass-wkb_n-20-1.57-2000-50-50-60000.png) |
| Num. Real | ![图片](misc/nlse-ur-standard-100-1.57-20000-50-50-60000.png) | ![图片](misc/nlse-ur-wkb_n-20-1.57-2000-50-50-60000.png) |
| Num. Imag. | ![图片](misc/nlse-ui-standard-100-1.57-20000-50-50-60000.png) | ![图片](misc/nlse-ui-wkb_n-20-1.57-2000-50-50-60000.png) |
