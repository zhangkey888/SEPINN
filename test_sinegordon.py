#!-*- coding:utf-8 -*-

import os
import torch
import argparse
import numpy as np
import matplotlib.pyplot as plt
import time

from equations.SineGordon import SineGordon
from models.continuous_time import Standard, WKB, WKB_N, Standard_N
from solvers.pinn.loss import ContTimePinnLoss
from solvers.pinn.trainer import PINN

def visualize(uh: np.ndarray, x0: float=0, x1: float=1, T: float=1, save_fname: str="test.png"):

    xn, tn = uh.shape
    dx = (x1 - x0) / xn
    dt = T / tn

    x, t = np.mgrid[x0:x1:dx, 0:T:dt]

    fig, ax = plt.subplots(figsize=(10, 5))

    map = ax.pcolor(t.transpose(), x.transpose(), uh.transpose(), cmap="RdBu")
    fig.colorbar(map, ax=ax)
    ax.set_xlabel("Time", fontdict={"size": 16})
    ax.set_ylabel("Space", fontdict={"size": 16})

    fig.savefig(save_fname, dpi=100)

    plt.clf(); plt.cla(); plt.close()

def visualize_hamiltonian(eqn: SineGordon, u: np.ndarray, ut: np.ndarray, ux: np.ndarray, T: float=1, x0: float=0, x1: float=1, save_fname: str="test.png"):

    hamiltonian = eqn.calc_hamiltonian_numpy(u.transpose(1, 0, 2), ut.transpose(1, 0, 2), ux.transpose(1, 0, 2))

    fig, ax = plt.subplots()
    fig.set_tight_layout(True)

    t = np.linspace(0, T, num=u.shape[0])
    ax.plot(t, hamiltonian)
    ax.set_xlabel("Time", fontdict={"size": 16})
    ax.set_ylabel("Hamiltonian", fontdict={"size": 16})

    fig.savefig(save_fname, dpi=100)

    plt.clf(); plt.cla(); plt.close()

def visualize_init(u: np.ndarray, x0: float=0, x1: float=1, save_fname: str="test.png"):

    fig, ax = plt.subplots()

    x = np.linspace(x0, x1, num=u.shape[0])
    for d in range(u.shape[1]):
        ax.plot(x, u[:, d])

    fig.savefig(save_fname, dpi=100)

    plt.clf(); plt.cla(); plt.close()

class LossData(object):
    def __init__(self, a=0.9):
        self.a = a
        self.val = list()
        self.ema = list()
        self.cnt: int = 0

    def add(self, v):
        self.val.append(v)
        if self.cnt > 0:
            v0 = self.ema[-1]
        else:
            v0 = v
        self.ema.append(self.a * v0 + (1 - self.a) * v)
        self.cnt += 1

    def get_latest_value(self):
        if self.cnt > 0:
            return self.ema[-1]
        else:
            return 0

    def __len__(self):
        return self.cnt

def visualize_loss_curves(loss: LossData, x1: int=10000, save_fname: str="test.png", if_log: bool=False):
    
    fig, ax = plt.subplots()
    fig.set_tight_layout(True)

    x = np.arange(len(loss)) + 1
    x1 = min(x1, 1.05 * len(loss))
    ax.plot(x, loss.val, alpha=0.3)
    ax.plot(x, loss.ema, lw=2)
    if if_log:
        ax.set_yscale("log")
    ax.set_xlabel("Step", fontdict={"size": 16})
    ax.set_ylabel("Loss", fontdict={"size": 16})
    ax.set_xlim(left=0, right=x1)
    ax.grid(True)

    fig.savefig(save_fname, dpi=100)

    plt.clf(); plt.cla(); plt.close()

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--eq", type=str, default="sinegordon", choices=["sinegordon"])
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--model", type=str, default="standard", choices=["standard", "standard-n"])
    parser.add_argument("--loss", type=str, default="cont-time-pinn", choices=["cont-time-pinn"])
    parser.add_argument("--T", type=float, default=1.0)
    parser.add_argument("--dim_h", type=int, default=20)
    parser.add_argument("--pde_bs", type=int, default=1000)
    parser.add_argument("--bd_bs", type=int, default=50)
    parser.add_argument("--init_bs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--nIter", type=int, default=10000)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--gpu_id", type=int, default=0)
    

    args = parser.parse_args()

    return args
    
def main():

    args = parse_args()

    # device
    device = torch.device(f"cuda:{args.gpu_id:d}") if args.cuda else torch.device("cpu")

    # hyper-paramters
    eq_name = args.eq
    alpha = args.alpha
    model_name = args.model
    loss_name = args.loss
    T = args.T

    # training related hyper-parameters
    dim_h = args.dim_h
    pde_bs = args.pde_bs
    bd_bs = args.bd_bs
    init_bs = args.init_bs
    nIter = args.nIter

    # loss records
    loss_total_records = LossData()
    loss_pde_records = LossData()
    loss_boundary_records = LossData()
    loss_initial_records = LossData()

    eqn: SineGordon = None

    if eq_name == "sinegordon":
        eqn = SineGordon(T=T, alpha=alpha)
    else:
        raise NotImplementedError

    log_dir = f"logs/{eqn.info}/{model_name}-{loss_name}/dim_h={dim_h:d}-pde_bs={pde_bs:d}-bd_bs={bd_bs:d}-init_bs={init_bs:d}-nIter={nIter:d}-lr={args.lr:.2e}"

    if not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok = True)

    # visualize loss curves
    log_loss_dir = os.path.join(log_dir, "loss")
    if not os.path.exists(log_loss_dir):
        os.makedirs(log_loss_dir, exist_ok=True)
    
    if model_name == "standard":
        model = Standard(dim_hidden=dim_h, x0=eqn.x0, x1=eqn.x1, T=T, dim_in=eqn.dim_in, dim_out=eqn.dim_out)
    elif model_name == "standard-n":
        model = Standard_N(dim_hidden=dim_h, epsilon=1.0, x0=eqn.x0, x1=eqn.x1, T=T, hamiltonian_fn=eqn.calc_hamiltonian_by_t, dim_in=eqn.dim_in, dim_out=eqn.dim_out)
    model = model.to(device)

    if loss_name == "cont-time-pinn":
        loss_handler = ContTimePinnLoss(eqn=eqn, model=model)
    else:
        raise NotImplementedError
    
    pinn_pt = PINN(eqn=eqn, model=model, loss_handler=loss_handler, T=T, lr=args.lr, cuda=args.cuda, gpu_id=args.gpu_id)
    pinn = PINN(eqn=eqn, model=model, loss_handler=loss_handler, T=T, lr=args.lr, lbfgs_iter=20, lbfgs_total=nIter // 5, cuda=args.cuda, gpu_id=args.gpu_id)

    for it in range(min(12000, nIter // 5)):
        loss = pinn_pt.pretrain(init_bs=init_bs)

        if (it + 1) % 1000 == 0:
            print(f"[pre it {it + 1:d}] init = {loss.item()}")

            num_u, num_ut = eqn.get_num_init_results(model=model, Qx=100, device=device)
            visualize_init(num_u, eqn.x0, eqn.x1, save_fname=os.path.join(log_dir, "num_u_init.png"))
            visualize_init(num_ut, eqn.x0, eqn.x1, save_fname=os.path.join(log_dir, "num_ut_init.png"))

        # if (it + 1) % 4000 == 0:
        #     pinn_pt.opt.param_groups[0]['lr'] /= 4

    if model_name in ["wkb-n", "standard-n"]:

        x = torch.linspace(eqn.x0, eqn.x1, steps=100).view(-1, 1)
        u0_and_p_u0_t = eqn.exact_initial(x).to(device)
        u0 = u0_and_p_u0_t[:, 0:1]
        p_u0_t = u0_and_p_u0_t[:, 1:2]
        p_u0_x = eqn.exact_p_ux_initial(x).to(device)
        hamiltonian = eqn.calc_hamiltonian(u=u0.view(1, 100, -1), ut=p_u0_t.view(1, 100, -1), ux=p_u0_x.view(1, 100, -1))
        print(f"hamiltonian = {hamiltonian.item():.2f}")

        model.hamiltonian = hamiltonian
        model.normalize = True

    t0 = time.time()

    for it in range(nIter):

        loss_total, loss_pde, loss_bd, loss_init = pinn.train_step(inner_bs=pde_bs, bd_bs=bd_bs, init_bs=init_bs, time_slice=False)

        loss_total_records.add(loss_total.item())
        loss_pde_records.add(loss_pde.item())
        loss_boundary_records.add(loss_bd.item())
        loss_initial_records.add(loss_init.item())

        if (it + 1) % 100 == 0:
            t1 = time.time()
            print(f"[it {it + 1:d}: {t1 - t0:.2f}] pde = {loss_pde_records.get_latest_value()}, boundary = {loss_boundary_records.get_latest_value()}, init = {loss_initial_records.get_latest_value()}")

            num_u, num_ut = eqn.get_num_init_results(model, Qx=100, device=device)
            visualize_init(num_u, eqn.x0, eqn.x1, save_fname=os.path.join(log_dir, "num_u_init.png"))
            visualize_init(num_ut, eqn.x0, eqn.x1, save_fname=os.path.join(log_dir, "num_ut_init.png"))

            num_u, num_ut, num_ux = eqn.get_num_results(model, Qx=100, Qt=100, device=device)
            num_density = eqn.calc_hamiltonian_density_numpy(num_u.transpose(1, 0, 2), num_ut.transpose(1, 0, 2), num_ux.transpose(1, 0, 2))
            visualize(num_u[:, :, 0], eqn.x0, eqn.x1, pinn.T, os.path.join(log_dir, "num_u.png"))
            visualize(num_density.transpose(1, 0, 2)[:, :, 0], eqn.x0, eqn.x1, pinn.T, os.path.join(log_dir, "density.png"))
            visualize_hamiltonian(eqn, num_u, num_ut, num_ux, T=T, save_fname=os.path.join(log_dir, "hamiltonian_evolution.png"))

            visualize_loss_curves(loss_total_records, x1=nIter, save_fname=os.path.join(log_loss_dir, "total.png"), if_log=True)
            visualize_loss_curves(loss_pde_records, x1=nIter, save_fname=os.path.join(log_loss_dir, "pde.png"), if_log=True)
            visualize_loss_curves(loss_boundary_records, x1=nIter, save_fname=os.path.join(log_loss_dir, "boundary.png"), if_log=True)
            visualize_loss_curves(loss_initial_records, x1=nIter, save_fname=os.path.join(log_loss_dir, "initial.png"), if_log=True)

            t0 = time.time()

        if (it + 1) % (nIter * 3 // 4) == 0:
            pinn.opt.param_groups[0]['lr'] /= 4

    np.save(os.path.join(log_loss_dir, "total.npy"), np.array(loss_total_records))
    np.save(os.path.join(log_loss_dir, "pde.npy"), np.array(loss_pde_records))
    np.save(os.path.join(log_loss_dir, "boundary.npy"), np.array(loss_boundary_records))
    np.save(os.path.join(log_loss_dir, "initial.npy"), np.array(loss_initial_records))

    np.save(os.path.join(log_dir, "num_u.npy"), num_u)

if __name__ == "__main__":
    main()    
