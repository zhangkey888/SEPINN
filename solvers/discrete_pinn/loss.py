#!-*- coding:utf-8 -*-

import torch
import torch.nn as nn

from models.continuous_time import Standard, WKB, WKB_N
from equations.eqn_base import Equation
from equations.LSE import LSE
from equations.NLSE import NLSE
from conservation_law.normalized_method.models.utils import derivative

class PINN_Loss(object):
    def __init__(self, eqn: Equation) -> None:
        self.eqn = eqn

    def pde_loss(self, x: torch.Tensor, t: torch.Tensor):
        raise NotImplementedError

    def boundary_loss(self, t: torch.Tensor):
        raise NotImplementedError

    def initial_loss(self, x: torch.Tensor):
        raise NotImplementedError
    
class LSE_PINN_Loss(PINN_Loss):

    def __init__(self, eqn: LSE) -> None:
        super(LSE_PINN_Loss, self).__init__(eqn=eqn)

    def pde_loss(self, x: torch.Tensor, t: torch.Tensor):
        u = self.eqn.forward(x, t)
        ur = u[:, 0]
        ui = u[:, 1]

        p_ur_t = derivative(ur, t)
        p_ur_x = derivative(ur, x)

        p_ui_x = derivative(ui, x)
        p_ui_t = derivative(ui, t)

        p_ur_xx = derivative(p_ur_x, x)
        p_ui_xx = derivative(p_ui_x, x)

        vx = self.eqn.v(x)

        # subequation for real part and imaginary part
        residual_r = -self.eqn.epsilon * p_ui_t + self.eqn.epsilon * self.eqn.epsilon / 2 * p_ur_xx - vx * ur
        residual_i = self.eqn.epsilon * p_ur_t + self.eqn.epsilon * self.eqn.epsilon / 2 * p_ui_xx - vx * ui

        loss = torch.square(residual_r) + torch.square(residual_i)

        return loss
    
    def boundary_loss(self, t: torch.Tensor):
        x0 = torch.empty_like(t).fill_(self.eqn.x0).requires_grad_(True)
        x1 = torch.empty_like(t).fill_(self.eqn.x1).requires_grad_(True)

        u_x0 = self.eqn.forward(x0, t)
        u_x1 = self.eqn.forward(x1, t)

        p_u_x_x0 = derivative(u_x0, x0)
        p_u_x_x1 = derivative(u_x1, x1)

        bd_loss = torch.square(u_x0 - u_x1) + torch.square(p_u_x_x0 - p_u_x_x1)

        return bd_loss
    
    def initial_loss(self, x: torch.Tensor):
        t = torch.zeros_like(x).requires_grad_(True)

        u = self.eqn.forward(x, t)

        init_loss = torch.square(u - self.eqn.initial(x))

        return init_loss

class NLSE_PINN_Loss(PINN_Loss):

    def __init__(self, eqn: NLSE) -> None:
        super(NLSE_PINN_Loss, self).__init__(eqn=eqn)

    def pde_loss(self, x: torch.Tensor, t: torch.Tensor):

        f = self.eqn.pde(x, t)

        loss = torch.square(f).sum(1)

        return loss
    
    def boundary_loss(self, t: torch.Tensor):

        x0 = torch.empty_like(t).fill_(self.eqn.x0).requires_grad_(True)
        x1 = torch.empty_like(t).fill_(self.eqn.x1).requires_grad_(True)

        u_x0 = self.eqn.forward(x0, t)
        u_x1 = self.eqn.forward(x1, t)

        p_u_x_x0 = derivative(u_x0, x0)
        p_u_x_x1 = derivative(u_x1, x1)

        bd_loss = torch.square(u_x0 - u_x1) + torch.square(p_u_x_x0 - p_u_x_x1)

        return bd_loss
    
    def initial_loss(self, x: torch.Tensor):
        t = torch.zeros_like(x).requires_grad_(True)

        u = self.eqn.forward(x, t)

        init_loss = torch.square(u - self.eqn.initial(x))

        return init_loss