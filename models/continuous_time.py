#!-*- coding:utf-8 -*-

import torch
import torch.nn as nn

from models.utils import SimpleNet, weight_init

class ModelBase(nn.Module):
    def __init__(self, dim_in: int=2, dim_hidden: int=10, dim_out: int=2, x0: float=0.0, x1: float=1.0, T: float=1.0) -> None:
        super().__init__()

        self.net = None
        self.x0 = x0
        self.x1 = x1
        self.T = T

    def forward(self, x, t):
        raise NotImplementedError

class Standard(ModelBase):
    def __init__(self, dim_in: int=2, dim_hidden: int=10, dim_out: int=2, x0: float=0.0, x1: float=1.0, T: float=1.0) -> None:
        super(Standard, self).__init__(dim_in, dim_hidden, dim_out, x0, x1, T)

        self.net = SimpleNet(dim_in=dim_in, dim_hidden=dim_hidden, dim_out=dim_out)

    def forward(self, x, t):
        x = 2 * (x - self.x0) / (self.x1 - self.x0) - 1
        t = 2 * t / self.T - 1

        return self.net(x, t)
    
class WKB(ModelBase):
    def __init__(self, dim_in: int=2, dim_hidden: int=10, dim_out: int=2, epsilon: float=1.0, x0: float=0.0, x1: float=1.0, T: float=1.0) -> None:
        super(WKB, self).__init__(dim_in, dim_hidden, dim_out, x0, x1, T)

        self.eps = epsilon

        self.net = SimpleNet(dim_in=dim_in, dim_hidden=dim_hidden, dim_out=dim_out)

    def forward(self, x, t):

        x = 2 * (x - self.x0) / (self.x1 - self.x0) - 1
        t = 2 * t / self.T - 1
        
        r = self.net(x, t)
        A = r[..., 0:1]
        P = r[..., 1:2]
        A = torch.relu(A)
        P = torch.tanh(P) * torch.pi
        ur = A * torch.cos(P / self.eps)
        ui = A * torch.sin(P / self.eps)
        u = torch.cat((ur, ui), dim=-1)

        return u
    
class WKB_N(ModelBase):
    def __init__(self, dim_in: int=2, dim_hidden: int=10, dim_out: int=2, epsilon: float=1.0, x0: float=0.0, x1: float=1.0, T: float=1.0) -> None:
        super(WKB_N, self).__init__(dim_in, dim_hidden, dim_out, x0, x1, T)

        self.eps = epsilon

        self.net = SimpleNet(dim_in=dim_in, dim_hidden=dim_hidden, dim_out=dim_out)

        self.normalize = False
        self.mass = None

    def calc_exact_mass(self, u: torch.Tensor):
        mass = torch.square(u).sum(1).mean() * (self.x1 - self.x0)
        return mass
    
    def calc_mass_by_t(self, t, sample_size: int=100):
        """
        every element of t must equal
        """
        # generate data
        t_size = t.size(0)
        x = torch.linspace(self.x0, self.x1, sample_size).to(t.device)
        x = x.view(1, -1, 1).expand(t_size, sample_size, 1).reshape(-1, 1)
        t = t.view(-1, 1, 1).expand(t_size, sample_size, 1).reshape(-1, 1)

        # normalize inputs
        x = 2 * (x - self.x0) / (self.x1 - self.x0) - 1
        t = 2 * t / self.T - 1
        
        # get outputs
        u = self.net(x, t).view(t_size, sample_size, -1)

        # calculate mass
        mass = torch.square(u).sum(2).mean(1, keepdim=True) * (self.x1 - self.x0)

        return mass
    
    def calc_mass(self, t, sample_size: int=200):
        """
        every element of t must equal
        """
        if not self.normalize:
            mass = self.calc_mass_by_t(t, sample_size)
        else:
            mass = self.mass

        return mass

    def forward(self, x, t):

        # normalize inputs
        x_ = 2 * (x - self.x0) / (self.x1 - self.x0) - 1
        t_ = 2 * t / self.T - 1

        u = self.net(x_, t_)
        # A = r[..., 0:1]
        # P = r[..., 1:2]

        if self.normalize:
            mass = self.calc_mass_by_t(t)
            u = u / torch.sqrt(mass) * torch.sqrt(self.mass)
        
        # P = torch.sigmoid(P) * torch.pi

        # ur = A.mul(torch.cos(P / self.eps))
        # ui = A.mul(torch.sin(P / self.eps))

        # u = torch.cat((ur, ui), dim=1)

        # if self.normalize:
        #     mass_ = self.calc_exact_mass(u)

        return u
