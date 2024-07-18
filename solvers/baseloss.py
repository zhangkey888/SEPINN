#!-*- coding:utf-8 -*-

import torch

from models.continuous_time import ModelBase
from equations.eqn_base import Equation

class BaseLoss(object):
    def __init__(self, eqn: Equation, model: ModelBase) -> None:
        self.eqn = eqn
        self.model = model

    def pde_loss(self, x: torch.Tensor, t: torch.Tensor):
        raise NotImplementedError

    def boundary_loss(self, t: torch.Tensor):
        raise NotImplementedError

    def initial_loss(self, x: torch.Tensor):
        raise NotImplementedError
