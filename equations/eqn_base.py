#！-*- coding:utf-8 -*-

import torch

from models.continuous_time import ModelBase

class Equation(object):
    def __init__(self, x0: float=0, x1: float=1, T: float=1.0, name="Schrodinger") -> None:
        self.x0 = x0
        self.x1 = x1
        self.T = T

        self.dim_in = 2
        self.dim_out = 1

        self.name = name
        self.hamiltonian = None
        
    def exact_initial(self, x: torch.Tensor):
        raise NotImplementedError
    
    def num_initial(self, model: ModelBase, x: torch.Tensor):
        raise NotImplementedError
    
    def exact_boundary(self, t: torch.Tensor):
        raise NotImplementedError
    
    def num_boundary(self, model: ModelBase, t: torch.Tensor):
        raise NotImplementedError
        
    def exact_pde(self, x: torch.Tensor, t: torch.Tensor):
        raise NotImplementedError
    
    def num_pde(self, model: ModelBase, x: torch.Tensor, t: torch.Tensor):
        raise NotImplementedError
    
    def calc_hamiltonian(self, u: torch.Tensor, htype="mass"):
        raise NotImplementedError
    
    def calc_hamiltonian_by_t(self, t: torch.Tensor, model: ModelBase, sample_size: int=100, htype="mass"):
        raise NotImplementedError
    