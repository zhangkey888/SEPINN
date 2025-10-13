#!-*- coding:utf-8 -*-

import torch
import numpy as np
import time

from equations.eqn_base import Equation
from models.continuous_time import ModelBase
from models.utils import derivative
from solvers.baseloss import BaseLoss

class PINN(object):
    def __init__(self, eqn: Equation, model: ModelBase, loss_handler: BaseLoss, T: float=1.0, lr=1e-3, lbfgs_iter: int=10, lbfgs_total: int=10000, cuda: bool=False, gpu_id: int=0) -> None:
        super().__init__()

        self.eqn = eqn
        self.model = model
        self.loss_handler = loss_handler
        self.T = T
        self.lr=lr
        self.opt = torch.optim.Adam(model.net.parameters(), lr=self.lr, betas=(0.9, 0.999))
        # 专用于仅优化 M 的优化器（若模型含 M 且其参数可训练）
        self.opt_M = None
        if hasattr(model, 'M'):
            M_params = [p for p in model.M.parameters() if p.requires_grad]
            if len(M_params) > 0:
                self.opt_M = torch.optim.Adam(M_params, lr=self.lr, betas=(0.9, 0.999))
        # self.opt = torch.optim.SGD(
#     model.net.parameters(),
#     lr=lr,          # 初始学习率通常比Adam大10倍
#     momentum=0.9,     # 模拟Adam的惯性效果
#     nesterov=True,    # 启用Nesterov加速
#     weight_decay=1e-4 # 如果原Adam有weight_decay需保留
# )
        self.opt_lbfgs = torch.optim.LBFGS(model.net.parameters(), lr=lr, max_iter=lbfgs_iter)

        self.lbfgs_step = 0
        self.lbfgs_total = lbfgs_total

        self.device = torch.device(f"cuda:{gpu_id}") if cuda else torch.device("cpu")

        self.grad_out = None
        self.model.register_full_backward_hook(self.hook)
        
        # 二阶段训练相关属性
        self.stage1_completed = False
        self.stage1_params = None

    def hook(self, module, grad_in, grad_out):
        self.grad_out = grad_out[0]

    def collect_loss(self, inner_bs: int=100, bd_bs: int=100, init_bs: int=100, time_slice: bool=False):
        
        torch.manual_seed(42)
        self.opt.zero_grad()

        # pde loss
        x = torch.rand(size=(inner_bs, 1)) * (self.eqn.x1 - self.eqn.x0) + self.eqn.x0
        if not time_slice:
            t = torch.rand(size=(inner_bs, 1)) * self.T
        else:
            t = torch.rand(size=(1,)) * self.T
        x = x.requires_grad_(True).to(self.device)
        t = t.requires_grad_(True).to(self.device)
        self.model.record_alpha_diff = True
        loss_pde = self.loss_handler.pde_loss(x, t).mean()# * (self.eqn.x1 - self.eqn.x0) * self.T
        self.model.record_alpha_diff = False

        # boundary loss
        t = torch.rand(size=(bd_bs, 1)) * self.T
        t = t.requires_grad_(True).to(self.device)
        loss_bd = self.loss_handler.boundary_loss(t).mean()# * self.T

        # initial loss
        x = torch.rand(size=(init_bs, 1)) * (self.eqn.x1 - self.eqn.x0) + self.eqn.x0
        x = x.requires_grad_(True).to(self.device)
        loss_init = self.loss_handler.initial_loss(x).mean()# * (self.eqn.x1 - self.eqn.x0)
        
        x = torch.rand(size=(inner_bs, 1)) * (self.eqn.x1 - self.eqn.x0) + self.eqn.x0
        if not time_slice:
            t = torch.rand(size=(inner_bs, 1)) * self.T
        else:
            t = torch.rand(size=(1,)) * self.T
        x = x.requires_grad_(True).to(self.device)
        t = t.requires_grad_(True).to(self.device)
        loss_hamiltonian = self.loss_handler.hamiltonian_loss(x, t).mean()
        # np_loss = np.array([loss_pde.item(), loss_bd.item(), loss_init.item()])
        # w = 3 * np_loss / np.sum(np_loss)
        w = np.array([1.0, 1.0, 1.0])

        loss_total = w[0] * loss_pde + w[1] * loss_bd + w[2] * loss_init 

        return loss_total, loss_pde, loss_bd, loss_init

    def train_step(self, inner_bs: int=100, bd_bs: int=100, init_bs: int=100, time_slice: bool=False):

        self.opt.zero_grad()
        
        loss_total, loss_pde, loss_bd, loss_init = self.collect_loss(inner_bs=inner_bs, bd_bs=bd_bs, init_bs=init_bs, time_slice=time_slice)

        loss_total.backward()
        self.opt.step()

        return loss_total, loss_pde, loss_bd, loss_init

    def train_step_M_only(self, inner_bs: int=100, bd_bs: int=100, init_bs: int=100, time_slice: bool=False):
        # 冻结主网络参数，确保无梯度更新
        for p in self.model.net.parameters():
            p.requires_grad_(False)

        if self.opt_M is None:
            # 回退到常规 step
            return self.train_step(inner_bs=inner_bs, bd_bs=bd_bs, init_bs=init_bs, time_slice=time_slice)

        self.opt_M.zero_grad()

        loss_total, loss_pde, loss_bd, loss_init = self.collect_loss(inner_bs=inner_bs, bd_bs=bd_bs, init_bs=init_bs, time_slice=time_slice)

        loss_total.backward()
        self.opt_M.step()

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
    
    def train_stage1(self, inner_bs: int=100, bd_bs: int=100, init_bs: int=100, time_slice: bool=False,epochs: int=100):
        torch.manual_seed(42)
        self.opt.zero_grad()

        # pde loss
        x = torch.rand(size=(inner_bs, 1)) * (self.eqn.x1 - self.eqn.x0) + self.eqn.x0
        if not time_slice:
            t = torch.rand(size=(inner_bs, 1)) * self.T
        else:
            t = torch.rand(size=(1,)) * self.T
        x = x.requires_grad_(True).to(self.device)
        t = t.requires_grad_(True).to(self.device)
        self.model.record_alpha_diff = True
        loss_pde = self.loss_handler.pde_loss(x, t).mean()# * (self.eqn.x1 - self.eqn.x0) * self.T
        self.model.record_alpha_diff = False

        # boundary loss
        t = torch.rand(size=(bd_bs, 1)) * self.T
        t = t.requires_grad_(True).to(self.device)
        loss_bd = self.loss_handler.boundary_loss(t).mean()# * self.T

        # initial loss
        x = torch.rand(size=(init_bs, 1)) * (self.eqn.x1 - self.eqn.x0) + self.eqn.x0
        x = x.requires_grad_(True).to(self.device)
        loss_init = self.loss_handler.initial_loss(x).mean()# * (self.eqn.x1 - self.eqn.x0)
        
        x = torch.rand(size=(inner_bs, 1)) * (self.eqn.x1 - self.eqn.x0) + self.eqn.x0
        if not time_slice:
            t = torch.rand(size=(inner_bs, 1)) * self.T
        else:
            t = torch.rand(size=(1,)) * self.T
        x = x.requires_grad_(True).to(self.device)
        t = t.requires_grad_(True).to(self.device)
        loss_hamiltonian = self.loss_handler.hamiltonian_loss(x, t).mean()
        # np_loss = np.array([loss_pde.item(), loss_bd.item(), loss_init.item()])
        # w = 3 * np_loss / np.sum(np_loss)
        w = np.array([1.0, 1.0, 1.0])

        loss_total = w[0] * loss_pde + w[1] * loss_bd + w[2] * loss_init + 0*loss_hamiltonian

        loss_total.backward()
        self.opt.step()
        return loss_total, loss_pde, loss_bd, loss_init

    def train_stage2(self, inner_bs: int=100, bd_bs: int=100, init_bs: int=100, time_slice: bool=False,epochs: int=100):
        torch.manual_seed(42)
        self.opt_M.zero_grad()

        # pde loss
        x = torch.rand(size=(inner_bs, 1)) * (self.eqn.x1 - self.eqn.x0) + self.eqn.x0
        if not time_slice:
            t = torch.rand(size=(inner_bs, 1)) * self.T
        else:
            t = torch.rand(size=(1,)) * self.T
        x = x.requires_grad_(True).to(self.device)
        t = t.requires_grad_(True).to(self.device)
        self.model.record_alpha_diff = True
        loss_pde = self.loss_handler.pde_loss_hamiton(x, t).mean()# * (self.eqn.x1 - self.eqn.x0) * self.T
        self.model.record_alpha_diff = False

        # boundary loss
        t = torch.rand(size=(bd_bs, 1)) * self.T
        t = t.requires_grad_(True).to(self.device)
        loss_bd = self.loss_handler.boundary_loss_hamiton(t).mean()# * self.T

        # initial loss
        x = torch.rand(size=(init_bs, 1)) * (self.eqn.x1 - self.eqn.x0) + self.eqn.x0
        x = x.requires_grad_(True).to(self.device)
        loss_init = self.loss_handler.initial_loss_hamiton(x).mean()# * (self.eqn.x1 - self.eqn.x0)
        
        x = torch.rand(size=(inner_bs, 1)) * (self.eqn.x1 - self.eqn.x0) + self.eqn.x0
        if not time_slice:
            t = torch.rand(size=(inner_bs, 1)) * self.T
        else:
            t = torch.rand(size=(1,)) * self.T
        x = x.requires_grad_(True).to(self.device)
        t = t.requires_grad_(True).to(self.device)
        loss_hamiltonian = self.loss_handler.hamiltonian_loss_hamiton(x, t).mean()
        # np_loss = np.array([loss_pde.item(), loss_bd.item(), loss_init.item()])
        # w = 3 * np_loss / np.sum(np_loss)
        w = np.array([1.0, 1.0, 1.0])

        loss_total = w[0] * loss_pde + w[1] * loss_bd + w[2] * loss_init + 3*loss_hamiltonian

        loss_total.backward()
        self.opt_M.step()
        return loss_total, loss_pde, loss_bd, loss_init


    def train_stage2_fitm(self, inner_bs: int=100, bd_bs: int=100, init_bs: int=100, time_slice: bool=False,epochs: int=100):
        torch.manual_seed(42)
        self.opt.zero_grad()

        # pde loss
        x = torch.rand(size=(inner_bs, 1)) * (self.eqn.x1 - self.eqn.x0) + self.eqn.x0
        if not time_slice:
            t = torch.rand(size=(inner_bs, 1)) * self.T
        else:
            t = torch.rand(size=(1,)) * self.T
        x = x.requires_grad_(True).to(self.device)
        t = t.requires_grad_(True).to(self.device)
        self.model.record_alpha_diff = True
        loss_pde = self.loss_handler.pde_loss_hamiton(x, t).mean()# * (self.eqn.x1 - self.eqn.x0) * self.T
        self.model.record_alpha_diff = False

        # boundary loss
        t = torch.rand(size=(bd_bs, 1)) * self.T
        t = t.requires_grad_(True).to(self.device)
        loss_bd = self.loss_handler.boundary_loss_hamiton(t).mean()# * self.T

        # initial loss
        x = torch.rand(size=(init_bs, 1)) * (self.eqn.x1 - self.eqn.x0) + self.eqn.x0
        x = x.requires_grad_(True).to(self.device)
        loss_init = self.loss_handler.initial_loss_hamiton(x).mean()# * (self.eqn.x1 - self.eqn.x0)
        
        x = torch.rand(size=(inner_bs, 1)) * (self.eqn.x1 - self.eqn.x0) + self.eqn.x0
        if not time_slice:
            t = torch.rand(size=(inner_bs, 1)) * self.T
        else:
            t = torch.rand(size=(1,)) * self.T
        x = x.requires_grad_(True).to(self.device)
        t = t.requires_grad_(True).to(self.device)
        # loss_hamiltonian = self.loss_handler.hamiltonian_loss_hamiton(x, t).mean()
        # np_loss = np.array([loss_pde.item(), loss_bd.item(), loss_init.item()])
        # w = 3 * np_loss / np.sum(np_loss)
        w = np.array([1.0, 1.0, 1.0])

        loss_total = w[0] * loss_pde + w[1] * loss_bd + w[2] * loss_init 

        loss_total.backward()
        self.opt.step()
        return loss_total, loss_pde, loss_bd, loss_init    

    def train_stage2_consM(self, inner_bs: int=100, bd_bs: int=100, init_bs: int=100, time_slice: bool=False,epochs: int=100):
        torch.manual_seed(42)
        self.opt.zero_grad()

        # pde loss
        x = torch.rand(size=(inner_bs, 1)) * (self.eqn.x1 - self.eqn.x0) + self.eqn.x0
        if not time_slice:
            t = torch.rand(size=(inner_bs, 1)) * self.T
        else:
            t = torch.rand(size=(1,)) * self.T
        x = x.requires_grad_(True).to(self.device)
        t = t.requires_grad_(True).to(self.device)
        self.model.record_alpha_diff = True
        loss_pde = self.loss_handler.pde_loss_hamiton_M(x, t).mean()# * (self.eqn.x1 - self.eqn.x0) * self.T
        self.model.record_alpha_diff = False

        # boundary loss
        t = torch.rand(size=(bd_bs, 1)) * self.T
        t = t.requires_grad_(True).to(self.device)
        loss_bd = self.loss_handler.boundary_loss_hamiton_M(t).mean()# * self.T

        # initial loss
        x = torch.rand(size=(init_bs, 1)) * (self.eqn.x1 - self.eqn.x0) + self.eqn.x0
        x = x.requires_grad_(True).to(self.device)
        loss_init = self.loss_handler.initial_loss_hamiton_M(x).mean()# * (self.eqn.x1 - self.eqn.x0)
        
        x = torch.rand(size=(inner_bs, 1)) * (self.eqn.x1 - self.eqn.x0) + self.eqn.x0
        if not time_slice:
            t = torch.rand(size=(inner_bs, 1)) * self.T
        else:
            t = torch.rand(size=(1,)) * self.T
        x = x.requires_grad_(True).to(self.device)
        t = t.requires_grad_(True).to(self.device)
        # loss_hamiltonian = self.loss_handler.hamiltonian_loss_hamiton(x, t).mean()
        # np_loss = np.array([loss_pde.item(), loss_bd.item(), loss_init.item()])
        # w = 3 * np_loss / np.sum(np_loss)
        w = np.array([1.0, 1.0, 1.0])

        loss_total = w[0] * loss_pde + w[1] * loss_bd + w[2] * loss_init 

        loss_total.backward()
        self.opt.step()
        return loss_total, loss_pde, loss_bd, loss_init    