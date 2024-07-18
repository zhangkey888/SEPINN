#!-*- coding:utf-8 -*-

import torch

from models.continuous_time import ModelBase
from equations.eqn_base import Equation
from solvers.baseloss import BaseLoss

class ContTimePinnLoss(BaseLoss):
    def __init__(self, eqn: Equation, model: ModelBase) -> None:
        super(ContTimePinnLoss, self).__init__(eqn, model)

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

    
