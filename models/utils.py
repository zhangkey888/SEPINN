#!-*- coding:utf-8 -*-

import torch
import torch.nn as nn

class SinAct(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x):
        return torch.sin(x)

class ResBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()

        self.linear = nn.Linear(dim, dim)
        self.act = nn.Tanh()
        # self.act = SinAct()

    def forward(self, x):
        y = self.act(self.linear(x))
        # y = y + x

        return y
    
def weight_init(m):
    if isinstance(m, nn.Linear) or isinstance(m, nn.BatchNorm1d):
        nn.init.xavier_normal_(m.weight)
        nn.init.zeros_(m.bias)

class SimpleNet(nn.Module):
    def __init__(self, dim_in: int=1, dim_hidden: int=10, dim_out: int=2) -> None:
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(dim_in, dim_hidden), 
            nn.Tanh(),
            ResBlock(dim_hidden), 
            ResBlock(dim_hidden), 
            ResBlock(dim_hidden), 
            nn.Linear(dim_hidden, dim_out)
        )

    def forward(self, x, t):

        xt = torch.cat((x, t), dim=1)
        u = self.net(xt)

        return u
    
class netA(nn.Module):
    def __init__(self, dim_hidden: int=10) -> None:
        super().__init__()

        self.net = SimpleNet(dim_hidden=dim_hidden, dim_out=1)

    def forward(self, x, t):
        return self.net(x, t)
    
class netPhi(nn.Module):
    def __init__(self, dim_hidden: int=10) -> None:
        super().__init__()

        self.backbone = SimpleNet(dim_hidden=dim_hidden, dim_out=1)
        self.normalize = nn.Tanh()

    def forward(self, x, t):
        y = self.backbone(x, t)
        y = self.normalize(y) * torch.pi

        return y

def derivative(u: torch.Tensor, var: torch.Tensor):
    du = torch.autograd.grad(outputs=u, inputs=var,
                        grad_outputs=torch.ones_like(u),
                        create_graph = True, retain_graph = True)[0]
    
    return du