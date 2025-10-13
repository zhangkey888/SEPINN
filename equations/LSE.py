#!-*- coding:utf-8 -*-

import torch
import numpy as np

from equations.eqn_base import Equation
from models.continuous_time import ModelBase,MassNet
from models.utils import derivative

class LSE(Equation):
    def __init__(self, x0: float=0, x1: float=1, T: float=1.0, epsilon: float=1, name="LSE") -> None:
        super(LSE, self).__init__(x0=x0, x1=x1, T=T, name=name)

        self.epsilon = epsilon

        self.dim_out = 2

        self.info = f"{name}_x0={self.x0:.2f}_x1={self.x1:.2f}_T={self.T:.2f}_eps={self.epsilon:.2e}"

        
        
    def n0(self, x):
        return torch.exp(-25 * torch.square(x - 0.5))
    
    def s0(self, x):
        return -1 / 5 * torch.log(torch.exp(5 * (x - 0.5)) + torch.exp(-5 * (x - 0.5)))

    def v(self, x):
        return 10
    
    def exact_initial(self, x):
        radius = self.n0(x)
        theta = self.s0(x) / self.epsilon
        
        ur = radius * torch.cos(theta)
        ui = radius * torch.sin(theta)

        u = torch.cat((ur, ui), dim=1)

        return u
    
    def num_initial(self, model: ModelBase, x: torch.Tensor):
        
        t = torch.zeros_like(x)
        u = model(x, t)

        return u
    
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

        ur = u_x0[:, 0:1]
        ui = u_x0[:, 1:2]

        ux_x0_r = derivative(ur, x0)
        ux_x0_i = derivative(ui, x0)
        ux_x0 = torch.cat((ux_x0_r, ux_x0_i), dim=-1)

        ur = u_x1[:, 0:1]
        ui = u_x1[:, 1:2]

        ux_x1_r = derivative(ur, x1)
        ux_x1_i = derivative(ui, x1)
        ux_x1 = torch.cat((ux_x1_r, ux_x1_i), dim=-1)

        b0 = u_x0 - u_x1
        b1 = ux_x0 - ux_x1
        
        b = torch.cat((b0, b1), dim=-1)

        return b

    def num_boundary_hamiton(self, model: ModelBase, t: torch.Tensor):
        
        x0 = torch.empty_like(t).fill_(self.x0).requires_grad_(True)
        x1 = torch.empty_like(t).fill_(self.x1).requires_grad_(True)

        u_x0 = model.forward(x0, t)
        u_x1 = model.forward(x1, t)

        ur = u_x0[:, 0:1]
        ui = u_x0[:, 1:2]

        ux_x0_r = derivative(ur, x0)
        ux_x0_i = derivative(ui, x0)
        ux_x0 = torch.cat((ux_x0_r, ux_x0_i), dim=-1)

        ur = u_x1[:, 0:1]
        ui = u_x1[:, 1:2]

        ux_x1_r = derivative(ur, x1)
        ux_x1_i = derivative(ui, x1)
        ux_x1 = torch.cat((ux_x1_r, ux_x1_i), dim=-1)

        b0 = u_x0 - u_x1
        b1 = ux_x0 - ux_x1
        
        b = torch.cat((b0, b1), dim=-1)

        return b    
    
    def exact_pde(self, x: torch.Tensor, t: torch.Tensor):

        shape = x.size()[:-1]
        f = torch.zeros(size=(*shape, 2), dtype=x.dtype).to(x.device)

        return f
    
    def num_pde(self, model: ModelBase, x: torch.Tensor, t: torch.Tensor):

        u = model.forward(x, t)
        ur = u[:, 0:1]
        ui = u[:, 1:2]

        p_ur_x = derivative(ur, x)
        p_ur_t = derivative(ur, t)

        p_ui_x = derivative(ui, x)
        p_ui_t = derivative(ui, t)

        p_ur_xx = derivative(p_ur_x, x)
        p_ui_xx = derivative(p_ui_x, x)

        vx = self.v(x)

        fr = -self.epsilon * p_ui_t + self.epsilon * self.epsilon / 2 * p_ur_xx - vx * ur
        fi = self.epsilon * p_ur_t + self.epsilon * self.epsilon / 2 * p_ui_xx - vx * ui

        f = torch.cat((fr, fi), dim=-1)

        return f
    
    def num_pde_hamiton(self, model: ModelBase, x: torch.Tensor, t: torch.Tensor,u: torch.Tensor):

        

        ur = u[:, 0:1]
        ui = u[:, 1:2]

        p_ur_x = derivative(ur, x)
        p_ur_t = derivative(ur, t)

        p_ui_x = derivative(ui, x)
        p_ui_t = derivative(ui, t)

        p_ur_xx = derivative(p_ur_x, x)
        p_ui_xx = derivative(p_ui_x, x)

        vx = self.v(x)

        fr = -self.epsilon * p_ui_t + self.epsilon * self.epsilon / 2 * p_ur_xx - vx * ur
        fi = self.epsilon * p_ur_t + self.epsilon * self.epsilon / 2 * p_ui_xx - vx * ui

        f = torch.cat((fr, fi), dim=-1)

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

class LSE3(Equation):
    def __init__(self, x0: float=0, x1: float=1, T: float=1.0, epsilon: float=1, name="LSE") -> None:
        super(LSE3, self).__init__(x0=x0, x1=x1, T=T, name=name)

        self.epsilon = epsilon

    def n0(self, x):
        return torch.exp(-25 * torch.square(x - 0.5))
    
    def s0(self, x):
        return -1 / 5 * torch.log(torch.exp(5 * (x - 0.5)) + torch.exp(-5 * (x - 0.5)))

    def v(self, x):
        return 10
    
    def exact_initial(self, x):
        radius = self.n0(x)
        theta = self.s0(x) / self.epsilon
        
        ur = radius * torch.cos(theta)
        ui = radius * torch.sin(theta)

        u = torch.cat((ur, ui), dim=1)

        return u
    
    def num_initial(self, model: ModelBase, x: torch.Tensor):
        
        t = torch.zeros_like(x)
        u = model(x, t)

        return u
    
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

        ur = u_x0[:, 0:1]
        ui = u_x0[:, 1:2]

        ux_x0_r = derivative(ur, x0)
        ux_x0_i = derivative(ui, x0)
        ux_x0 = torch.cat((ux_x0_r, ux_x0_i), dim=-1)

        ur = u_x1[:, 0:1]
        ui = u_x1[:, 1:2]

        ux_x1_r = derivative(ur, x1)
        ux_x1_i = derivative(ui, x1)
        ux_x1 = torch.cat((ux_x1_r, ux_x1_i), dim=-1)

        b0 = u_x0 - u_x1
        b1 = ux_x0 - ux_x1
        
        b = torch.cat((b0, b1), dim=-1)

        return b
    
    def exact_pde(self, x: torch.Tensor, t: torch.Tensor):

        shape = x.size()[:-1]
        f = torch.zeros(size=(*shape, 2), dtype=x.dtype).to(x.device)

        return f
    
    def num_pde(self, model: ModelBase, x: torch.Tensor, t: torch.Tensor):

        u = model.forward(x, t)
        ur = u[:, 0:1]
        ui = u[:, 1:2]

        p_ur_x = derivative(ur, x)
        p_ur_t = derivative(ur, t)

        p_ui_x = derivative(ui, x)
        p_ui_t = derivative(ui, t)

        p_ur_xx = derivative(p_ur_x, x)
        p_ui_xx = derivative(p_ui_x, x)

        vx = self.v(x)

        fr = -self.epsilon * p_ui_t + self.epsilon * self.epsilon / 2 * p_ur_xx - vx * ur
        fi = self.epsilon * p_ur_t + self.epsilon * self.epsilon / 2 * p_ui_xx - vx * ui

        f = torch.cat((fr, fi), dim=-1)

        return f
