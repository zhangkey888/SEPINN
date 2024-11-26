#!-*- coding:utf-8 -*-

import torch
import numpy as np
from equations.eqn_base import Equation
from models.continuous_time import ModelBase
from models.utils import derivative

class SineGordon(Equation):
    def __init__(self, x0: float = -20, x1: float = 20, T: float = 1, alpha=1, name="SineGordon") -> None:
        super(SineGordon, self).__init__(x0, x1, T, name)

        self.alpha = alpha

        self.info = f"{name}_x0={self.x0:.2f}_x1={self.x1:.2f}_T={self.T:.2f}_alpha={self.alpha:.2e}"

    def exact_initial(self, x: torch.Tensor):
        
        u = torch.zeros_like(x)
        ut = 16 / (torch.exp(x) + torch.exp(-x))

        init = torch.cat((u, ut), dim=-1)

        return init
    
    def exact_p_ux_initial(self, x: torch.Tensor):

        return torch.zeros_like(x)
    
    def num_initial(self, model: ModelBase, x: torch.Tensor):
        
        t = torch.zeros_like(x).requires_grad_(True)
        
        u = model.forward(x, t)
        ut = derivative(u, t)

        init = torch.cat((u, ut), dim=-1)

        return init
    
    def exact_boundary(self, t: torch.Tensor):

        shape = t.size()[:-1]
        b0 = torch.zeros(size=(*shape, 1), dtype=t.dtype).to(t.device)
        b1 = torch.zeros(size=(*shape, 1), dtype=t.dtype).to(t.device)
        b = torch.cat((b0, b1), dim=-1)

        return b
    
    def num_boundary(self, model: ModelBase, t: torch.Tensor):
        
        x0 = torch.empty_like(t).fill_(self.x0).requires_grad_(True)
        x1 = torch.empty_like(t).fill_(self.x1).requires_grad_(True)

        u_x0 = model.forward(x0, t)
        u_x1 = model.forward(x1, t)
        
        ux_x0 = derivative(u_x0, x0)
        ux_x1 = derivative(u_x1, x1)

        b0 = u_x0 - u_x1
        b1 = ux_x0 - ux_x1
        
        b = torch.cat((b0, b1), dim=-1)

        return b
    
    def exact_pde(self, x: torch.Tensor, t: torch.Tensor):

        shape = x.size()[:-1]
        f = torch.zeros(size=(*shape, 1), dtype=x.dtype).to(x.device)

        return f
    
    def num_pde(self, model: ModelBase, x: torch.Tensor, t: torch.Tensor):
        u = model.forward(x, t)

        p_u_t = derivative(u, t)
        p_u_tt = derivative(p_u_t, t)

        p_ux = derivative(u, x)
        p_uxx = derivative(p_ux, x)

        f = p_u_tt + p_uxx - self.alpha * torch.sin(u)

        return f
    
    def calc_hamiltonian_density(self, u: torch.Tensor, ut: torch.Tensor, ux: torch.Tensor, htype="hamiltonian"):
        
        density = 1 / 2 * ut.pow(2.0) + 1 / 2 * ux.pow(2.0) + self.alpha * (1 - torch.cos(u))

        return density
    
    def calc_hamiltonian(self, u: torch.Tensor, ut: torch.Tensor, ux: torch.Tensor, htype="hamiltonian"):
        """
        u size = (t_size, x_size, u_dim)
        """
        
        hamiltonian = self.calc_hamiltonian_density(u, ut, ux).mean(1) * (self.x1 - self.x0)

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
        ut = derivative(u, t).view(t_size, sample_size, 1)
        ux = derivative(u, x).view(t_size, sample_size, 1)
        hamiltonian = self.calc_hamiltonian(u=u.view(t_size, sample_size, 1), ut=ut, ux=ux)

        return hamiltonian
    
    def calc_hamiltonian_density_numpy(self, u: np.ndarray, ut: np.ndarray, ux: np.ndarray, htype="hamiltonian"):
        
        density = 1 / 2 * np.square(ut) + 1 / 2 * np.square(ux) + self.alpha * (1 - np.cos(u))

        return density
    
    def calc_hamiltonian_numpy(self, u: np.ndarray, ut: np.ndarray, ux: np.ndarray, htype="hamiltonian"):
        
        hamiltonian = np.mean(self.calc_hamiltonian_density_numpy(u, ut, ux), axis=-2) * (self.x1 - self.x0)

        return hamiltonian

    def get_num_results(self, model: ModelBase, Qx: int, Qt: int, device = torch.device("cpu")):
        u = [None for _ in range(Qt)]
        ut = [None for _ in range(Qt)]
        ux = [None for _ in range(Qt)]

        dt = self.T / Qt
        
        x = torch.linspace(self.x0, self.x1, steps=Qx).view(-1, 1).requires_grad_(True).to(device)

        for n in range(Qt):
            t = torch.ones_like(x) * n * dt
            t = t.requires_grad_(True).to(device)

            u_ = model.forward(x, t)
            u_t_ = derivative(u_, t)
            u_x_ = derivative(u_, x)

            u[n] = u_.detach().cpu().numpy()
            ut[n] = u_t_.detach().cpu().numpy()
            ux[n] = u_x_.detach().cpu().numpy()

        u = np.stack(u, axis=1)
        ut = np.stack(ut, axis=1)
        ux = np.stack(ux, axis=1)

        return (u, ut, ux)

    def get_num_init_results(self, model: ModelBase, Qx: int, device = torch.device("cpu")):

        x = torch.linspace(self.x0, self.x1, steps=Qx).view(-1, 1).to(device)
        t = torch.zeros_like(x).to(device).requires_grad_(True)

        u = model.forward(x, t).view(Qx, -1)
        ut = derivative(u, t)

        u = u.detach().cpu().numpy()
        ut = ut.detach().cpu().numpy()

        return (u, ut)
