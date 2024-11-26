#!-*- coding:utf-8 -*-

import torch
import numpy as np
from equations.eqn_base import Equation
from models.continuous_time import ModelBase
from models.utils import derivative

class Maxwell(Equation):
    def __init__(self, x0: float = 0, x1: float = 1, T: float = 1, c=1, name="Maxwell") -> None:
        super(Maxwell, self).__init__(x0, x1, T, name)

        self.c = c

        self.dim_out = 2

        self.info = f"{name}_x0={self.x0:.2f}_x1={self.x1:.2f}_T={self.T:.2f}_c={self.c:.2e}"

    def exact_initial(self, x: torch.Tensor):
        """
        x size = (x_size, 1)
        """
        
        E = torch.exp(-100 * (x - 1 / 2).pow(2.0))
        B = torch.exp(-100 * (x - 1 / 2).pow(2.0))

        init = torch.cat((E, B), dim=-1)

        return init
    
    def num_initial(self, model: ModelBase, x: torch.Tensor):
        
        t = torch.zeros_like(x)
        
        init = model.forward(x, t)

        return init
    
    def exact_boundary(self, t: torch.Tensor):

        shape = t.size()[:-1]
        b0 = torch.zeros(size=(*shape, 2), dtype=t.dtype).to(t.device)
        b1 = torch.zeros(size=(*shape, 2), dtype=t.dtype).to(t.device)
        b = torch.cat((b0, b1), dim=-1)

        return b
    
    def num_boundary(self, model: ModelBase, t: torch.Tensor):
        
        x0 = torch.empty_like(t).fill_(self.x0).requires_grad_(True)
        x1 = torch.empty_like(t).fill_(self.x1).requires_grad_(True)

        u_x0 = model.forward(x0, t)
        u_x1 = model.forward(x1, t)

        E_x0 = u_x0[..., 0:1]
        E_x1 = u_x1[..., 0:1]

        B_x0 = u_x0[..., 1:2]
        B_x1 = u_x1[..., 1:2]
        
        Bx_x0 = derivative(B_x0, x0)
        Bx_x1 = derivative(B_x1, x1)

        b_E_x0 = E_x0
        b_E_x1 = E_x1
        b_B_x0 = Bx_x0
        b_B_x1 = Bx_x1
        
        b = torch.cat((b_E_x0, b_E_x1, b_B_x0, b_B_x1), dim=-1)

        return b
    
    def exact_pde(self, x: torch.Tensor, t: torch.Tensor):

        shape = x.size()[:-1]
        f = torch.zeros(size=(*shape, 2), dtype=x.dtype).to(x.device)

        return f
    
    def num_pde(self, model: ModelBase, x: torch.Tensor, t: torch.Tensor):
        u = model.forward(x, t)

        E = u[..., 0:1]
        B = u[..., 1:2]

        p_Et = derivative(E, t)
        p_Ex = derivative(E, x)

        p_Bt = derivative(B, t)
        p_Bx = derivative(B, x)

        f_E = p_Et - self.c * self.c * p_Bx
        f_B = p_Bt - self.c * self.c * p_Ex

        f = torch.cat((f_E, f_B), dim=-1)

        return f
    
    def calc_hamiltonian_density(self, u: torch.Tensor, htype="hamiltonian"):

        E = u[..., 0:1]
        B = u[..., 1:2]
        
        density = 1 / 2 * self.c * E.pow(2.0) + 1 / 2 * self.c * B.pow(2.0)

        return density
    
    def calc_hamiltonian(self, u: torch.Tensor, htype="hamiltonian"):
        """
        u size = (t_size, x_size, u_dim)
        """
        
        hamiltonian = self.calc_hamiltonian_density(u).mean(1) * (self.x1 - self.x0)

        return hamiltonian
    
    def calc_hamiltonian_by_t(self, t: torch.Tensor, model: ModelBase, sample_size: int=100, htype="hamiltonian"):
        """
        t size = (t_size, 1)
        """
        # generate data
        t_size = t.size(0)
        x = torch.linspace(self.x0, self.x1, sample_size).to(t.device).view(-1, 1)

        t = t.view(-1, 1, 1).expand(t_size, sample_size, 1).reshape(-1, 1).requires_grad_(True)
        x = x.view(1, -1, 1).expand(t_size, sample_size, 1).reshape(-1, 1).requires_grad_(True)

        u = model.forward(x, t, normalize=False)
        hamiltonian = self.calc_hamiltonian(u=u.view(t_size, sample_size, -1))

        return hamiltonian
    
    def calc_hamiltonian_density_numpy(self, u: np.ndarray, htype="hamiltonian"):

        E = u[..., 0:1]
        B = u[..., 1:2]
        
        density = 1 / 2 * self.c * np.power(E, 2.0) + 1 / 2 * self.c * np.power(B, 2.0)

        return density
    
    def calc_hamiltonian_numpy(self, u: np.ndarray, htype="hamiltonian"):
        
        hamiltonian = np.mean(self.calc_hamiltonian_density_numpy(u), axis=-2) * (self.x1 - self.x0)

        return hamiltonian

    def get_num_results(self, model: ModelBase, Qx: int, Qt: int, device = torch.device("cpu")) -> np.ndarray:
        u = [None for _ in range(Qt)]

        dt = self.T / Qt
        
        x = torch.linspace(self.x0, self.x1, steps=Qx).view(-1, 1).requires_grad_(True).to(device)

        for n in range(Qt):
            t = torch.ones_like(x) * n * dt
            t = t.requires_grad_(True).to(device)

            u_ = model.forward(x, t)

            u[n] = u_.detach().cpu().numpy()

        u = np.stack(u, axis=1)

        return u

    def get_num_init_results(self, model: ModelBase, Qx: int, device = torch.device("cpu")):

        x = torch.linspace(self.x0, self.x1, steps=Qx).view(-1, 1).to(device)
        t = torch.zeros_like(x).to(device).requires_grad_(True)

        u = model.forward(x, t).view(Qx, -1)

        u = u.detach().cpu().numpy()

        return u


class Maxwell3D(Equation):
    def __init__(self, x0: float = 0, x1: float = 1, y0: float = 0, y1: float = 1, z0: float = 0, z1: float = 1, T: float = 1, c=1, name="Maxwell3D") -> None:
        super(Maxwell3D, self).__init__(x0, x1, T, name)

        self.c = c

        self.dim_in = 4
        self.dim_out = 2

        self.info = f"{name}_x0={self.x0:.2f}_x1={self.x1:.2f}_y0={self.y0:.2f}_y1={self.y1:.2f}_z0={self.z0:.2f}_z1={self.z1:.2f}_T={self.T:.2f}_c={self.c:.2e}"

    def exact_initial(self, x: torch.Tensor):
        """
        x size = (x_size, 1)
        """
        
        E = torch.exp(-100 * (x - 1 / 2).pow(2.0))
        B = torch.exp(-100 * (x - 1 / 2).pow(2.0))

        init = torch.cat((E, B), dim=-1)

        return init
    
    def num_initial(self, model: ModelBase, x: torch.Tensor):
        
        t = torch.zeros_like(x)
        
        init = model.forward(x, t)

        return init
    
    def exact_boundary(self, t: torch.Tensor):

        shape = t.size()[:-1]
        b0 = torch.zeros(size=(*shape, 2), dtype=t.dtype).to(t.device)
        b1 = torch.zeros(size=(*shape, 2), dtype=t.dtype).to(t.device)
        b = torch.cat((b0, b1), dim=-1)

        return b
    
    def num_boundary(self, model: ModelBase, t: torch.Tensor):
        
        x0 = torch.empty_like(t).fill_(self.x0).requires_grad_(True)
        x1 = torch.empty_like(t).fill_(self.x1).requires_grad_(True)

        u_x0 = model.forward(x0, t)
        u_x1 = model.forward(x1, t)

        E_x0 = u_x0[..., 0:1]
        E_x1 = u_x1[..., 0:1]

        B_x0 = u_x0[..., 1:2]
        B_x1 = u_x1[..., 1:2]
        
        Bx_x0 = derivative(B_x0, x0)
        Bx_x1 = derivative(B_x1, x1)

        b_E_x0 = E_x0
        b_E_x1 = E_x1
        b_B_x0 = Bx_x0
        b_B_x1 = Bx_x1
        
        b = torch.cat((b_E_x0, b_E_x1, b_B_x0, b_B_x1), dim=-1)

        return b
    
    def exact_pde(self, x: torch.Tensor, t: torch.Tensor):

        shape = x.size()[:-1]
        f = torch.zeros(size=(*shape, 2), dtype=x.dtype).to(x.device)

        return f
    
    def num_pde(self, model: ModelBase, x: torch.Tensor, t: torch.Tensor):
        u = model.forward(x, t)

        E = u[..., 0:1]
        B = u[..., 1:2]

        p_Et = derivative(E, t)
        p_Ex = derivative(E, x)

        p_Bt = derivative(B, t)
        p_Bx = derivative(B, x)

        f_E = p_Et - self.c * self.c * p_Bx
        f_B = p_Bt - self.c * self.c * p_Ex

        f = torch.cat((f_E, f_B), dim=-1)

        return f
    
    def calc_hamiltonian_density(self, u: torch.Tensor, htype="hamiltonian"):

        E = u[..., 0:1]
        B = u[..., 1:2]
        
        density = 1 / 2 * self.c * E.pow(2.0) + 1 / 2 * self.c * B.pow(2.0)

        return density
    
    def calc_hamiltonian(self, u: torch.Tensor, htype="hamiltonian"):
        """
        u size = (t_size, x_size, u_dim)
        """
        
        hamiltonian = self.calc_hamiltonian_density(u).mean(1) * (self.x1 - self.x0)

        return hamiltonian
    
    def calc_hamiltonian_by_t(self, t: torch.Tensor, model: ModelBase, sample_size: int=100, htype="hamiltonian"):
        """
        t size = (t_size, 1)
        """
        # generate data
        t_size = t.size(0)
        x = torch.linspace(self.x0, self.x1, sample_size).to(t.device).view(-1, 1)

        t = t.view(-1, 1, 1).expand(t_size, sample_size, 1).reshape(-1, 1).requires_grad_(True)
        x = x.view(1, -1, 1).expand(t_size, sample_size, 1).reshape(-1, 1).requires_grad_(True)

        u = model.forward(x, t, normalize=False)
        hamiltonian = self.calc_hamiltonian(u=u.view(t_size, sample_size, -1))

        return hamiltonian
    
    def calc_hamiltonian_density_numpy(self, u: np.ndarray, htype="hamiltonian"):

        E = u[..., 0:1]
        B = u[..., 1:2]
        
        density = 1 / 2 * self.c * np.power(E, 2.0) + 1 / 2 * self.c * np.power(B, 2.0)

        return density
    
    def calc_hamiltonian_numpy(self, u: np.ndarray, htype="hamiltonian"):
        
        hamiltonian = np.mean(self.calc_hamiltonian_density_numpy(u), axis=-2) * (self.x1 - self.x0)

        return hamiltonian

    def get_num_results(self, model: ModelBase, Qx: int, Qt: int, device = torch.device("cpu")) -> np.ndarray:
        u = [None for _ in range(Qt)]

        dt = self.T / Qt
        
        x = torch.linspace(self.x0, self.x1, steps=Qx).view(-1, 1).requires_grad_(True).to(device)

        for n in range(Qt):
            t = torch.ones_like(x) * n * dt
            t = t.requires_grad_(True).to(device)

            u_ = model.forward(x, t)

            u[n] = u_.detach().cpu().numpy()

        u = np.stack(u, axis=1)

        return u

    def get_num_init_results(self, model: ModelBase, Qx: int, device = torch.device("cpu")):

        x = torch.linspace(self.x0, self.x1, steps=Qx).view(-1, 1).to(device)
        t = torch.zeros_like(x).to(device).requires_grad_(True)

        u = model.forward(x, t).view(Qx, -1)

        u = u.detach().cpu().numpy()

        return u
