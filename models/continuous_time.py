#!-*- coding:utf-8 -*-

import torch
import torch.nn as nn
from scipy.linalg import lstsq
import numpy as np

from models.utils import SimpleNet, weight_init

DEBUG = False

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

        self.record_alpha_diff = False
        self.alpha_diff_history = list()
        self.ham_min = list()
        self.ham_max = list()
    
    def calc_hamiltonian_by_t(self, t: torch.Tensor, sample_size: int=100):
        """
        every element of t must equal
        """
        
        hamiltonian = self.hamiltonian_fn(t, self, sample_size)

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
            hamiltonian = self.calc_hamiltonian_by_t(t, sample_size=100)
            # A = A / torch.sqrt(mass) * torch.sqrt(self.mass)
            alpha = torch.sqrt(self.hamiltonian) / torch.sqrt(hamiltonian)

            if self.record_alpha_diff:
                self.alpha_diff_history.append(torch.abs(alpha.min() - alpha.max()).item() / torch.abs(alpha.min()).item())
                self.ham_min.append(hamiltonian.min().item())
                self.ham_max.append(hamiltonian.max().item())

            if DEBUG:
                print(t.min().item(), t.max().item(), alpha.min().item(), alpha.max().item(), torch.abs(alpha.min() - alpha.max()) / torch.abs(alpha.min()))

        else:
            alpha = 1.0

        ur = A.mul(torch.cos(P / self.eps))
        ui = A.mul(torch.sin(P / self.eps))

        u = torch.cat((ur, ui), dim=1)
        u = u * alpha

        return u
    
class MassNet(nn.Module):
    def __init__(self, M: int=10, T: float=1.0, Rm: int=1.0):
        super().__init__()

        self.M = M
        self.T = T

        self.a = nn.Parameter(torch.rand(size=(1, M)) * 2 * Rm - Rm)
        self.b = nn.Parameter(torch.rand(size=(1, M)) * 2 * Rm - Rm)
        self.w = nn.Parameter(torch.rand(size=(M, 1)) * 2 * Rm - Rm)

        # self.a.requires_grad_(False)
        # self.b.requires_grad_(False)
        # self.w.requires_grad_(False)

    def forward(self, x):
        # normalize
        x = 2 * x / self.T - 1

        y = torch.matmul(x, self.a) + self.b
        y = torch.tanh(y)
        y = torch.matmul(y, self.w)
        y = torch.exp(y)

        return y
    
    def fit(self, t, M):
        # normalize
        t = 2 * t / self.T - 1

        A = torch.matmul(t, self.a) + self.b
        A = torch.tanh(A).detach().cpu().numpy()
        f = M.detach().cpu().numpy()
        logf = np.log(f)

        w = lstsq(A, logf)[0]
        # f_ = np.exp(A @ w)
        # print(f"residue = {np.linalg.norm(f_ - f) / np.linalg.norm(f)}")
        self.w.data = torch.from_numpy(w).to(self.a.device)
    
class WKB_gN(ModelBase):
    def __init__(self, dim_in: int=2, dim_hidden: int=10, dim_out: int=2, epsilon: float=1.0, x0: float=0.0, x1: float=1.0, T: float=1.0, gap_step: int=None, M_fit_step: int=10, hamiltonian_fn=None) -> None:
        super(WKB_gN, self).__init__(dim_in, dim_hidden, dim_out, x0, x1, T)

        self.eps = epsilon

        self.net = SimpleNet(dim_in=dim_in, dim_hidden=dim_hidden, dim_out=dim_out)

        self.normalize = False
        self.hamiltonian = None
        self.hamiltonian_fn = hamiltonian_fn

        self.M_mode = 10
        self.M = MassNet(M=10, T=T, Rm=1.0)
        self.gap_step = gap_step
        self.step_cnt = 0

        self.mode = "train"
    
    def calc_hamiltonian_by_t(self, t: torch.Tensor, sample_size: int=100):
        """
        every element of t must equal
        """
        
        hamiltonian = self.hamiltonian_fn(t, self, sample_size)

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
    
    def fit_M(self, samples: int=1000):
        t = torch.rand(samples, 1).to(self.M.a.device) * self.T
        ham = self.calc_hamiltonian_by_t(t, sample_size=100)
        self.M.fit(t, ham)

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
            alpha = 1.0
            # 允许对 M 反向传播：不强制 eval，不使用 no_grad
            # hamiltonian = self.M(t)
            # alpha = torch.sqrt(self.hamiltonian) / torch.sqrt(hamiltonian)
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
    
    def calc_hamiltonian_by_t(self, t: torch.Tensor, sample_size: int=100):
        """
        every element of t must equal
        """
        
        hamiltonian = self.hamiltonian_fn(t, self, sample_size)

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
            # hamiltonian = self.calc_hamiltonian_by_t(t, sample_size=100)
            # alpha = torch.sqrt(self.hamiltonian) / torch.sqrt(hamiltonian)
            alpha = 1.0
        else:
            alpha = 1.0

        u = u * alpha

        return u
