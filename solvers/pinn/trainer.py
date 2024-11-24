#!-*- coding:utf-8 -*-

import torch
import numpy as np

from equations.eqn_base import Equation
from models.continuous_time import ModelBase
from solvers.baseloss import BaseLoss

class PINN(object):
    def __init__(self, eqn: Equation, model: ModelBase, loss_handler: BaseLoss, T: float=1.0, lr=1e-3, lbfgs_iter: int=10, lbfgs_total: int=10000, cuda: bool=False, gpu_id: int=0) -> None:
        super().__init__()

        self.eqn = eqn
        self.model = model
        self.loss_handler = loss_handler
        self.T = T

        self.opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))
        self.opt_lbfgs = torch.optim.LBFGS(model.parameters(), lr=lr, max_iter=lbfgs_iter)

        self.lbfgs_step = 0
        self.lbfgs_total = lbfgs_total

        self.device = torch.device(f"cuda:{gpu_id}") if cuda else torch.device("cpu")

        self.grad_out = None
        self.model.register_full_backward_hook(self.hook)

    def hook(self, module, grad_in, grad_out):
        self.grad_out = grad_out[0]

    def train_step(self, inner_bs: int=100, bd_bs: int=100, init_bs: int=100, time_slice: bool=False):

        self.opt.zero_grad()

        # pde loss
        x = torch.rand(size=(inner_bs, 1)) * (self.eqn.x1 - self.eqn.x0) + self.eqn.x0
        if not time_slice:
            t = torch.rand(size=(inner_bs, 1)) * self.T
        else:
            t = torch.rand(size=(1,)) * self.T
        x = x.requires_grad_(True).to(self.device)
        t = t.requires_grad_(True).to(self.device)
        loss_pde = self.loss_handler.pde_loss(x, t).mean()# * (self.eqn.x1 - self.eqn.x0) * self.T

        # boundary loss
        t = torch.rand(size=(bd_bs, 1)) * self.T
        t = t.requires_grad_(True).to(self.device)
        loss_bd = self.loss_handler.boundary_loss(t).mean()# * self.T

        # initial loss
        x = torch.rand(size=(init_bs, 1)) * (self.eqn.x1 - self.eqn.x0) + self.eqn.x0
        x = x.requires_grad_(True).to(self.device)
        loss_init = self.loss_handler.initial_loss(x).mean()# * (self.eqn.x1 - self.eqn.x0)

        loss_total = loss_pde + loss_bd + loss_init

        loss_total.backward()
        self.opt.step()

        return loss_total, loss_pde, loss_bd, loss_init
        
    def lbfgs_closure(self, inner_bs: int=100, bd_bs: int=100, init_bs: int=100, time_slice: bool=False):
        self.opt_lbfgs.zero_grad()

        loss_total, loss_pde, loss_bd, loss_init = self.get_loss(inner_bs=inner_bs, bd_bs=bd_bs, init_bs=init_bs, time_slice=time_slice)
        loss_total.backward()

        self.lbfgs_step += 1

        if (self.lbfgs_step % 100 == 0):
            print(f"[LBFGS it {self.lbfgs_step:d}] pde = {loss_pde.item()}, boundary = {loss_bd.item()}, init = {loss_init.item()}")

        return loss_total
    
    def pretrain(self, init_bs: int=100):

        self.opt.zero_grad()

        # initial loss
        x = torch.rand(size=(init_bs, 1)) * (self.eqn.x1 - self.eqn.x0) + self.eqn.x0
        x = x.requires_grad_(True).to(self.device)
        loss = self.loss_handler.initial_loss(x).mean() * (self.eqn.x1 - self.eqn.x0)

        loss.backward()
        self.opt.step()

        return loss

    def get_num_results(self, Qx: int, Qt: int):
        u = [None for _ in range(Qt)]
        dt = self.T / Qt
        
        x = torch.linspace(self.eqn.x0, self.eqn.x1, steps=Qx).view(-1, 1).to(self.device)

        for n in range(Qt):
            with torch.no_grad():
                t = torch.ones_like(x) * n * dt
                t = t.to(self.device)

                u[n] = self.model.forward(x, t).detach().cpu().numpy()

        u = np.stack(u, axis=1)

        return u

    def get_num_init_results(self, Qx: int):
        with torch.no_grad():
            x = torch.linspace(self.eqn.x0, self.eqn.x1, steps=Qx).view(-1, 1).to(self.device)
            t = torch.zeros_like(x).to(self.device)

            u = self.model.forward(x, t).view(Qx, -1)

        return u.detach().cpu().numpy()
