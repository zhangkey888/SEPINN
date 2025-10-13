#!-*- coding:utf-8 -*-

import torch
import numpy as np

from equations.eqn_base import Equation
from models.continuous_time import ModelBase
from models.utils import derivative

class AllenCahn(Equation):
    def __init__(self, x0: float=-1, x1: float=1, T: float=1.0, epsilon: float=0.01, name="AllenCahn") -> None:
        super(AllenCahn, self).__init__(x0=x0, x1=x1, T=T, name=name)

        self.epsilon = epsilon

        self.dim_out = 1

        self.info = f"{name}_x0={self.x0:.2f}_x1={self.x1:.2f}_T={self.T:.2f}_eps={self.epsilon:.2e}"

    
    
    def exact_initial(self, x):
        u=torch.square(x)*torch.cos(np.pi*x)
        
        return u

    
    
    def num_initial(self, model: ModelBase, x: torch.Tensor):
        
        t = torch.zeros_like(x)
        u = model(x, t)

        return u
    
    def exact_boundary(self, t: torch.Tensor):

        shape = t.size()[:-1]
        b0 = torch.zeros(size=(*shape, 1), dtype=t.dtype).to(t.device)
        b1 = torch.zeros(size=(*shape, 1), dtype=t.dtype).to(t.device)
        b = torch.cat((b0, b1), dim=-1)

        return b
    
    def num_boundary(self, model: ModelBase, t: torch.Tensor):
    
    # 创建边界点 x0 = -1, x1 = 1
      x0 = torch.empty_like(t).fill_(self.x0).requires_grad_(True)  # x0 = -1
      x1 = torch.empty_like(t).fill_(self.x1).requires_grad_(True)   # x1 = 1

    # 计算边界处的函数值
      u_x0 = model.forward(x0, t)  # u(-1, t)
      u_x1 = model.forward(x1, t)  # u(1, t)

    # 计算边界处的导数值
    # 由于 u 现在是实数，直接对 u_x0 和 u_x1 求导
      ux_x0 = derivative(u_x0, x0)  # ux(-1, t)
      ux_x1 = derivative(u_x1, x1)  # ux(1, t)

    # 应用周期性边界条件: u(-1,t) = u(1,t) 和 ux(-1,t) = ux(1,t)
    # 这等价于计算差值，理想情况下应该为0
      b0 = u_x0 - u_x1  # u(-1,t) - u(1,t) = 0
      b1 = ux_x0 - ux_x1  # ux(-1,t) - ux(1,t) = 0
      
    # 将两个边界条件拼接在一起
      b = torch.cat((b0, b1), dim=-1)

      return b
    
    def exact_pde(self, x: torch.Tensor, t: torch.Tensor):

        
        f = 0

        return f
    
   
    
    def num_pde(self, model: ModelBase, x: torch.Tensor, t: torch.Tensor):

    # 前向传播获取u值
      u = model.forward(x, t)  # u现在是实数，形状应为 [batch_size, 1]

    # 计算一阶导数
      u_t = derivative(u, t)  # u对t的偏导
      u_x = derivative(u, x)  # u对x的偏导

    # 计算二阶导数
      u_xx = derivative(u_x, x)  # u对x的二阶偏导

    # 计算方程右端项: epsilon^2 * u_xx + 5*(u - u^3)
      rhs = self.epsilon * self.epsilon * u_xx + 5.0 * (u - u*u*u)

    # 计算PDE残差: u_t - [epsilon^2 * u_xx + 5*(u - u^3)]
      f = u_t - rhs

      return f
    def calc_hamiltonian_density(self, u: torch.Tensor, htype="mass") -> torch.Tensor:

        density = torch.square(u).sum(-1, keepdim=True)

        return density
    
    def calc_hamiltonian(self, u: torch.Tensor, htype="mass") -> torch.Tensor:
        """
        u size = (t_size, x_size, u_dim)
        """

        hamiltonian = None

        if htype == "mass":
            hamiltonian = self.calc_hamiltonian_density(u).mean(1) * (self.x1 - self.x0)
        else:
            raise NotImplementedError
        
        return hamiltonian
    
    def calc_hamiltonian_by_t(self, t: torch.Tensor, model: ModelBase, sample_size: int=100, htype="mass"):
        """
        t size = (t_size, 1)
        """
        # generate data
        t_size = t.size(0)
        x = torch.linspace(self.x0, self.x1, sample_size).to(t.device).view(-1, 1)

        t = t.view(-1, 1, 1).expand(t_size, sample_size, 1).reshape(-1, 1)
        x = x.view(1, -1, 1).expand(t_size, sample_size, 1).reshape(-1, 1)

        u = model.forward(x, t, normalize=False)
        hamiltonian = self.calc_hamiltonian(u=u.view(t_size, sample_size, -1), htype=htype)

        return hamiltonian

    def get_num_results(self, model: ModelBase, Qx: int, Qt: int, device = torch.device("cpu")):
        u = [None for _ in range(Qt)]

        dt = self.T / Qt
        
        x = torch.linspace(self.x0, self.x1, steps=Qx).view(-1, 1).to(device)

        for n in range(Qt):
            with torch.no_grad():
                t = torch.ones_like(x) * n * dt
                t = t.to(device)

                u_ = model.forward(x, t)
                u[n] = u_.detach().cpu().numpy()

        u = np.stack(u, axis=1)

        return u

    def get_num_init_results(self, model: ModelBase, Qx: int, device = torch.device("cpu")):
        with torch.no_grad():
            x = torch.linspace(self.x0, self.x1, steps=Qx).view(-1, 1).to(device)
            t = torch.zeros_like(x).to(device)

            u = model.forward(x, t).view(Qx, -1)

        u = u.detach().cpu().numpy()

        return u

