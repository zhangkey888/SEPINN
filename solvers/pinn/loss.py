#!-*- coding:utf-8 -*-

import torch

from models.continuous_time import ModelBase
from equations.eqn_base import Equation
from solvers.baseloss import BaseLoss
import torch
import torch.nn as nn

import numpy as np
from models.utils import derivative

class ContTimePinnLoss(BaseLoss):
    def __init__(self, eqn: Equation, model: ModelBase) -> None:
        super(ContTimePinnLoss, self).__init__(eqn, model)
        self.device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")

    def pde_loss_hamiton_M(self, x: torch.Tensor, t: torch.Tensor):
        exa_f = self.eqn.exact_pde(x, t)
        u=self.model.forward(x,t)
        hamiltonian = self.model.calc_hamiltonian_by_t(t, sample_size=100)
        # hamiltonian = self.model.M(t)
        alpha = torch.sqrt(self.model.hamiltonian) / torch.sqrt(hamiltonian)
        u=u*alpha
        num_f = self.eqn.num_pde_hamiton(self.model, x, t,u)
        loss = torch.square(num_f - exa_f).sum(-1)
        return loss

    def boundary_loss_hamiton_M(self, t: torch.Tensor):
        exa_g = self.eqn.exact_boundary(t)
        x0 = torch.empty_like(t).fill_(self.model.x0).requires_grad_(True)
        x1 = torch.empty_like(t).fill_(self.model.x1).requires_grad_(True)

        u_x0 = self.model.forward(x0, t)
        hamiltonian = self.model.calc_hamiltonian_by_t(t, sample_size=100)
        # hamiltonian = self.model.M(t)
        alpha = torch.sqrt(self.model.hamiltonian) / torch.sqrt(hamiltonian)
        u_x0=u_x0*alpha
        u_x1 = self.model.forward(x1, t)
        u_x1=u_x1*alpha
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
        
        num_g = torch.cat((b0, b1), dim=-1)
        
        
        loss = torch.square(num_g - exa_g).sum(-1)
        return loss

    def initial_loss_hamiton_M(self, x: torch.Tensor):
        exa_h = self.eqn.exact_initial(x)
        t = torch.zeros_like(x)
        num_h = self.eqn.num_initial(self.model, x)
        hamiltonian = self.model.calc_hamiltonian_by_t(t, sample_size=100)
        # hamiltonian = self.model.M(t)
        alpha = torch.sqrt(self.model.hamiltonian) / torch.sqrt(hamiltonian)
        num_h=num_h*alpha
        loss = torch.square(num_h - exa_h).sum(-1)
        return loss

    def hamiltonian_loss_hamiton_M(self, x: torch.Tensor, t: torch.Tensor):
        x_1 = torch.linspace(self.eqn.x0, self.eqn.x1, steps=100).view(-1, 1).to(self.device)
        u0 = self.eqn.exact_initial(x_1).view(1, 100, -1)
        u = self.model.forward(x, t)
        hamiltonian = self.model.calc_hamiltonian_by_t(t, sample_size=100)
        # hamiltonian = self.model.M(t)
        alpha = torch.sqrt(self.model.hamiltonian) / torch.sqrt(hamiltonian)
        u=u*alpha
        hamiltonian = self.eqn.calc_hamiltonian(u0, htype="mass")
        hamiltonian1=self.eqn.calc_hamiltonian(u, htype="mass")
        loss = torch.square(hamiltonian - hamiltonian1).sum(-1)
        return loss


    def pde_loss_hamiton(self, x: torch.Tensor, t: torch.Tensor):
        exa_f = self.eqn.exact_pde(x, t)
        u=self.model.forward(x,t)
        hamiltonian = self.model.M(t)
        alpha = torch.sqrt(self.model.hamiltonian) / torch.sqrt(hamiltonian)
        u=u*alpha
        num_f = self.eqn.num_pde_hamiton(self.model, x, t,u)
        loss = torch.square(num_f - exa_f).sum(-1)
        return loss

    def boundary_loss_hamiton(self, t: torch.Tensor):
        exa_g = self.eqn.exact_boundary(t)
        x0 = torch.empty_like(t).fill_(self.model.x0).requires_grad_(True)
        x1 = torch.empty_like(t).fill_(self.model.x1).requires_grad_(True)

        u_x0 = self.model.forward(x0, t)
        hamiltonian = self.model.M(t)
        alpha = torch.sqrt(self.model.hamiltonian) / torch.sqrt(hamiltonian)
        u_x0=u_x0*alpha
        u_x1 = self.model.forward(x1, t)
        u_x1=u_x1*alpha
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
        
        num_g = torch.cat((b0, b1), dim=-1)
        
        
        loss = torch.square(num_g - exa_g).sum(-1)
        return loss

    def initial_loss_hamiton(self, x: torch.Tensor):
        exa_h = self.eqn.exact_initial(x)
        t = torch.zeros_like(x)
        num_h = self.eqn.num_initial(self.model, x)
        hamiltonian = self.model.M(t)
        alpha = torch.sqrt(self.model.hamiltonian) / torch.sqrt(hamiltonian)
        num_h=num_h*alpha
        loss = torch.square(num_h - exa_h).sum(-1)
        return loss

    def hamiltonian_loss_hamiton(self, x: torch.Tensor, t: torch.Tensor):
        x_1 = torch.linspace(self.eqn.x0, self.eqn.x1, steps=100).view(-1, 1).to(self.device)
        u0 = self.eqn.exact_initial(x_1).view(1, 100, -1)
        u = self.model.forward(x, t)
        hamiltonian = self.model.M(t)
        alpha = torch.sqrt(self.model.hamiltonian) / torch.sqrt(hamiltonian)
        u=u*alpha
        hamiltonian = self.eqn.calc_hamiltonian(u0, htype="mass")
        hamiltonian1=self.eqn.calc_hamiltonian(u, htype="mass")
        loss = torch.square(hamiltonian - hamiltonian1).sum(-1)
        return loss

    def pde_loss(self, x: torch.Tensor, t: torch.Tensor):
        exa_f = self.eqn.exact_pde(x, t)
        num_f = self.eqn.num_pde(self.model, x, t)
        loss = torch.square(num_f - exa_f).sum(-1)
        return loss

    def boundary_loss(self, t: torch.Tensor):
        exa_g = self.eqn.exact_boundary(t)
        num_g = self.eqn.num_boundary(self.model, t)
        
        loss = torch.square(num_g - exa_g).sum(-1)
        return loss

    def initial_loss(self, x: torch.Tensor):
        exa_h = self.eqn.exact_initial(x)
        num_h = self.eqn.num_initial(self.model, x)
        loss = torch.square(num_h - exa_h).sum(-1)
        return loss

    def hamiltonian_loss(self, x: torch.Tensor, t: torch.Tensor):
        x_1 = torch.linspace(self.eqn.x0, self.eqn.x1, steps=100).view(-1, 1).to(self.device)
        u0 = self.eqn.exact_initial(x_1).view(1, 100, -1)
        u = self.model.forward(x, t)
        hamiltonian = self.eqn.calc_hamiltonian(u0, htype="mass")
        hamiltonian1=self.eqn.calc_hamiltonian(u, htype="mass")
        loss = torch.square(hamiltonian - hamiltonian1).sum(-1)
        return loss

class DiscTimePinnLoss(BaseLoss):
    def __init__(self, eqn: Equation, model: ModelBase, model1: ModelBase) -> None:
        super().__init__(eqn, model)

        self.model1 = model1

    def pde_loss(self, x: torch.Tensor, t: torch.Tensor):
        exa_f = self.eqn.exact_pde(x, t)
        num_f = self.eqn.num_pde(self.model, x, t)
        loss = torch.square(num_f - exa_f).sum(-1)
        return loss

    def boundary_loss(self, t: torch.Tensor):
        exa_g = self.eqn.exact_boundary(t)
        num_g = self.eqn.num_boundary(t)
        loss = torch.square(num_g - exa_g).sum(-1)
        return loss

    def initial_loss(self, x: torch.Tensor):
        exa_h = self.eqn.exact_initial(x)
        num_h = self.eqn.num_initial(x)
        loss = torch.square(num_h - exa_h).sum(-1)
        return loss

    
