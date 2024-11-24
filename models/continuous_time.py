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
        ur = A * torch.cos(P / self.eps)
        ui = A * torch.sin(P / self.eps)
        u = torch.cat((ur, ui), dim=-1)

        return u
    
class WKB_N(ModelBase):
    def __init__(self, dim_in: int=2, dim_hidden: int=10, dim_out: int=2, epsilon: float=1.0, x0: float=0.0, x1: float=1.0, T: float=1.0, hamiltonian_fn=None) -> None:
        super(WKB_N, self).__init__(dim_in, dim_hidden, dim_out, x0, x1, T)

        self.eps = epsilon

        self.net = SimpleNet(dim_in=dim_in, dim_hidden=dim_hidden, dim_out=dim_out)

        self.normalize = False
        self.hamiltonian = None
        self.hamiltonian_fn = hamiltonian_fn
    
    def calc_hamiltonian_by_t(self, t: torch.Tensor, hamiltonian_fn, sample_size: int=100):
        """
        every element of t must equal
        """
        # generate data
        # t = t.view(-1, 1)
        t_size = t.size(0)
        x = torch.linspace(self.x0, self.x1, sample_size).to(t.device).view(-1, 1)

        # hamiltonian = [None for _ in range(t_size)]

        # for i in range(t_size):
        #     t_ = t[i:i+1, :].expand_as(x)
        #     u = self.forward(x, t_, normalize=False)

        #     # calculate hamiltonian
        #     hamiltonian[i] = hamiltonian_fn(u)

        # hamiltonian = torch.stack(hamiltonian, dim=0)

        t = t.view(-1, 1, 1).expand(t_size, sample_size, 1).reshape(-1, 1)
        x = x.view(1, -1, 1).expand(t_size, sample_size, 1).reshape(-1, 1)

        u = self.forward(x, t, normalize=False).view(t_size, sample_size, -1)
        hamiltonian = hamiltonian_fn(u)

        return hamiltonian
    
    def calc_hamiltonian(self, t, sample_size: int=200):
        """
        every element of t must equal
        """
        if not self.normalize:
            hamiltonian = self.calc_hamiltonian_by_t(t, self.hamiltonian_fn, sample_size)
        else:
            hamiltonian = self.hamiltonian

        return hamiltonian

    def forward(self, x: torch.Tensor, t: torch.Tensor, normalize: bool=None):

        # normalize inputs
        x_ = 2 * (x - self.x0) / (self.x1 - self.x0) - 1
        t_ = 2 * t / self.T - 1

        if (t_.size(0) == 1):
            t_ = t_.expand_as(x_)

        r = self.net(x_, t_)
        A = r[..., 0:1]
        P = r[..., 1:2]

        if normalize is None:
            normalize = self.normalize

        if normalize:
            hamiltonian = self.calc_hamiltonian_by_t(t, hamiltonian_fn=self.hamiltonian_fn)
            # A = A / torch.sqrt(mass) * torch.sqrt(self.mass)
            alpha = torch.sqrt(self.hamiltonian) / torch.sqrt(hamiltonian)
        else:
            alpha = 1.0

        ur = A.mul(torch.cos(P / self.eps))
        ui = A.mul(torch.sin(P / self.eps))

        u = torch.cat((ur, ui), dim=1)
        u = u * alpha

        return u
 
class Standard_N(ModelBase):
    def __init__(self, dim_in: int=2, dim_hidden: int=10, dim_out: int=2, epsilon: float=1.0, x0: float=0.0, x1: float=1.0, T: float=1.0, hamiltonian_fn=None) -> None:
        super(Standard_N, self).__init__(dim_in, dim_hidden, dim_out, x0, x1, T)

        self.eps = epsilon

        self.net = SimpleNet(dim_in=dim_in, dim_hidden=dim_hidden, dim_out=dim_out)

        self.normalize = False
        self.hamiltonian = None
        self.hamiltonian_fn = hamiltonian_fn
    
    def calc_hamiltonian_by_t(self, t: torch.Tensor, hamiltonian_fn, sample_size: int=100):
        """
        every element of t must equal
        """
        # generate data
        t_size = t.size(0)
        x = torch.linspace(self.x0, self.x1, sample_size).to(t.device).view(-1, 1)

        t = t.view(-1, 1, 1).expand(t_size, sample_size, 1).reshape(-1, 1)
        x = x.view(1, -1, 1).expand(t_size, sample_size, 1).reshape(-1, 1)

        u = self.forward(x, t, normalize=False).view(t_size, sample_size, -1)
        hamiltonian = hamiltonian_fn(u)

        return hamiltonian
    
    def calc_hamiltonian(self, t, sample_size: int=200):
        """
        every element of t must equal
        """
        if not self.normalize:
            hamiltonian = self.calc_hamiltonian_by_t(t, self.hamiltonian_fn, sample_size)
        else:
            hamiltonian = self.hamiltonian

        return hamiltonian

    def forward(self, x: torch.Tensor, t: torch.Tensor, normalize: bool=None):

        # normalize inputs
        x_ = 2 * (x - self.x0) / (self.x1 - self.x0) - 1
        t_ = 2 * t / self.T - 1

        if (t_.size(0) == 1):
            t_ = t_.expand_as(x_)

        u = self.net(x_, t_)

        if normalize is None:
            normalize = self.normalize

        if normalize:
            hamiltonian = self.calc_hamiltonian_by_t(t, hamiltonian_fn=self.hamiltonian_fn)
            alpha = torch.sqrt(self.hamiltonian) / torch.sqrt(hamiltonian)
        else:
            alpha = 1.0

        u = u * alpha

        return u
