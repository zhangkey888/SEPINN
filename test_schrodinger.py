#!-*- coding:utf-8 -*-

import os
import torch
import argparse
import numpy as np
import matplotlib.pyplot as plt
import time
from typing import List

from equations.LSE import LSE
from equations.NLSE import NLSE
from models.continuous_time import Standard, WKB, WKB_N, Standard_N, WKB_gN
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

def visualize_mass(u: np.ndarray, T: float=1, x0: float=0, x1: float=1, save_fname: str="test.png"):

    u = u.transpose(1, 0, 2)
    mass = np.square(u).sum(2).mean(1) * (x1 - x0)

    fig, ax = plt.subplots()
    fig.set_tight_layout(True)

    t = np.linspace(0, T, num=u.shape[0])
    ax.plot(t, mass)
    ax.set_xlabel("Time", fontdict={"size": 16})
    ax.set_ylabel("Mass", fontdict={"size": 16})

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
    def __init__(self, a=0.9, val: List = None, ema: List = None):
        self.a = a
        self.val = val if val is not None else list()
        self.ema = ema if ema is not None else list()
        self.cnt: int = len(self.val)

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
    
    def __sub__(self, other):
        val = np.array(self.val) - np.array(other.val)
        ema = np.array(self.ema) - np.array(other.ema)
        return LossData(a=self.a, val=val.tolist(), ema=ema.tolist())


def visualize_loss_curves(loss: LossData, x1: int=10000, save_fname: str="test.png", scale: str="log"):
    
    fig, ax = plt.subplots()
    fig.set_tight_layout(True)

    x = np.arange(len(loss)) + 1
    x1 = min(x1, 1.05 * len(loss))
    ax.plot(x, loss.val, alpha=0.3)
    ax.plot(x, loss.ema, lw=2)
    ax.set_yscale(scale)
    ax.set_xlabel("Step", fontdict={"size": 16})
    ax.set_ylabel("Loss", fontdict={"size": 16})
    ax.set_xlim(left=0, right=x1)
    ax.grid(True)

    fig.savefig(save_fname, dpi=100)

    plt.clf(); plt.cla(); plt.close()

def visualize_multloss_curves(losses: List[LossData], labels: List[str], x1: int=10000, save_fname: str="test.png", if_log: bool=False):
    
    fig, ax = plt.subplots()
    fig.set_tight_layout(True)

    x = np.arange(len(losses[0])) + 1
    x1 = min(x1, 1.05 * len(losses[0]))
    for i, loss in enumerate(losses):
        ax.plot(x, loss.val, alpha=0.3)
        ax.plot(x, loss.ema, lw=2, label=f"{labels[i]}")
    if if_log:
        ax.set_yscale("log")
    ax.set_xlabel("Step", fontdict={"size": 16})
    ax.set_ylabel("Loss", fontdict={"size": 16})
    ax.set_xlim(left=0, right=x1)
    ax.grid(True)
    ax.legend(loc="upper right", prop={"size": 12}, ncol=len(labels))

    fig.savefig(save_fname, dpi=100)

    plt.clf(); plt.cla(); plt.close()

def visualize_diff_curves(diff: list, x1: int=10000, save_fname: str="test.png", if_log: bool=False):
    
    fig, ax = plt.subplots()
    fig.set_tight_layout(True)

    x = np.arange(len(diff)) + 1
    x1 = min(x1, 1.05 * len(diff))
    ax.plot(x, diff, lw=2)
    if if_log:
        ax.set_yscale("log")
    ax.set_xlabel("Step", fontdict={"size": 16})
    ax.set_ylabel("Diff", fontdict={"size": 16})
    ax.set_xlim(left=0, right=x1)
    ax.grid(True)

    fig.savefig(save_fname, dpi=100)

    plt.clf(); plt.cla(); plt.close()

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--eq", type=str, default="LSE")
    parser.add_argument("--eps", type=float, default=1.0)
    parser.add_argument("--model", type=str, default="standard", choices=["standard", "wkb", "wkb-n", "standard-n", "wkb-gn"])
    parser.add_argument("--loss", type=str, default="cont-time-pinn", choices=["cont-time-pinn"])
    parser.add_argument("--T", type=float, default=1.57079633)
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
    epsilon = args.eps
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
    loss0_total_records = LossData()
    loss0_pde_records = LossData()
    loss0_boundary_records = LossData()
    loss0_initial_records = LossData()
    loss1_total_records = LossData()
    loss1_pde_records = LossData()
    loss1_boundary_records = LossData()
    loss1_initial_records = LossData()

    if eq_name == "LSE":
        eqn = LSE(epsilon=epsilon, T=T)
    elif eq_name == "NLSE":
        eqn = NLSE(dim_hidden=dim_h, T=T)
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
        model = Standard(dim_hidden=dim_h, x0=eqn.x0, x1=eqn.x1, T=T)
    elif model_name == "wkb":
        model = WKB(dim_hidden=dim_h, epsilon=epsilon, x0=eqn.x0, x1=eqn.x1, T=T)
    elif model_name == "wkb-n":
        model = WKB_N(dim_hidden=dim_h, epsilon=epsilon, x0=eqn.x0, x1=eqn.x1, T=T, hamiltonian_fn=eqn.calc_hamiltonian_by_t)
    elif model_name == "standard-n":
        model = Standard_N(dim_hidden=dim_h, epsilon=epsilon, x0=eqn.x0, x1=eqn.x1, T=T, hamiltonian_fn=eqn.calc_hamiltonian_by_t)
    elif model_name == "wkb-gn":
        model = WKB_gN(dim_hidden=dim_h, epsilon=epsilon, x0=eqn.x0, x1=eqn.x1, T=T, hamiltonian_fn=eqn.calc_hamiltonian_by_t, gap_step=1, M_fit_step=30)
    model = model.to(device)

    if model_name == "wkb-gn":
        model.M = model.M.to(device)

    if loss_name == "cont-time-pinn":
        loss_handler = ContTimePinnLoss(eqn=eqn, model=model)
    else:
        raise NotImplementedError
    
    pinn_pt = PINN(eqn=eqn, model=model, loss_handler=loss_handler, T=T, lr=args.lr, cuda=args.cuda, gpu_id=args.gpu_id)
    pinn = PINN(eqn=eqn, model=model, loss_handler=loss_handler, T=T, lr=args.lr, lbfgs_iter=20, lbfgs_total=nIter // 5, cuda=args.cuda, gpu_id=args.gpu_id)

    # for it in range(min(6000, nIter // 5)):
    #     loss = pinn_pt.pretrain(init_bs=init_bs)

    #     if (it + 1) % 1000 == 0:
    #         print(f"[pre it {it + 1:d}] init = {loss.item()}")

    #         uh = eqn.get_num_init_results(model=model, Qx=100, device=device)
    #         visualize_init(uh, eqn.x0, eqn.x1, save_fname=os.path.join(log_dir, "num_u_init.png"))

    #     # if (it + 1) % 4000 == 0:
    #     #     pinn_pt.opt.param_groups[0]['lr'] /= 4

    if model_name in ["wkb-n", "standard-n", "wkb-gn"]:

        x = torch.linspace(eqn.x0, eqn.x1, steps=100).view(-1, 1)
        u0 = eqn.exact_initial(x).to(device).view(1, 100, -1)
        hamiltonian = eqn.calc_hamiltonian(u0, htype="mass")
        print(f"hamiltonian = {hamiltonian.item():.2f}")

        model.hamiltonian = hamiltonian
        model.normalize = True

    grad = LossData()
    t0 = time.time()

    if model_name == "wkb-gn":
        pinn.model.fit_M(samples=1000)

    for it in range(nIter):

        loss_total, loss_pde, loss_bd, loss_init = pinn.train_step(inner_bs=pde_bs, bd_bs=bd_bs, init_bs=init_bs, time_slice=False)

        loss_total0, loss_pde0, loss_bd0, loss_init0 = pinn.collect_loss(inner_bs=pde_bs, bd_bs=bd_bs, init_bs=init_bs, time_slice=False)

        if model_name == "wkb-gn" and it % 1 == 0:
            pinn.model.fit_M(samples=1000)

            loss_total1, loss_pde1, loss_bd1, loss_init1 = pinn.collect_loss(inner_bs=pde_bs, bd_bs=bd_bs, init_bs=init_bs, time_slice=False)

            loss1_total_records.add(loss_total1.item())
            loss1_pde_records.add(loss_pde1.item())
            loss1_boundary_records.add(loss_bd1.item())
            loss1_initial_records.add(loss_init1.item())

            # print(f"[it {it}], before backward: total = {loss_total.item():.4e}, pde = {loss_pde.item():.4e}, bd = {loss_bd.item():.4e}, init = {loss_init.item():.4e}")
            # print(f"[it {it}], before fit M: total = {loss_total0.item():.4e}, pde = {loss_pde0.item():.4e}, bd = {loss_bd0.item():.4e}, init = {loss_init0.item():.4e}")
            # print(f"[it {it}], after fit M: total = {loss_total1.item():.4e}, pde = {loss_pde1.item():.4e}, bd = {loss_bd1.item():.4e}, init = {loss_init1.item():.4e}")

        grad.add(torch.square(pinn.grad_out).mean().item())

        loss_total_records.add(loss_total.item())
        loss_pde_records.add(loss_pde.item())
        loss_boundary_records.add(loss_bd.item())
        loss_initial_records.add(loss_init.item())

        loss0_total_records.add(loss_total0.item())
        loss0_pde_records.add(loss_pde0.item())
        loss0_boundary_records.add(loss_bd0.item())
        loss0_initial_records.add(loss_init0.item())

        if (it + 1) % 100 == 0:
            if model_name == "wkb-gn":
                pinn.model.mode = "inference"
            t1 = time.time()
            print(f"[it {it + 1:d}: {t1 - t0:.2f}] pde = {loss_pde_records.get_latest_value()}, boundary = {loss_boundary_records.get_latest_value()}, init = {loss_initial_records.get_latest_value()}")

            uh = eqn.get_num_init_results(model=model, Qx=100, device=device)
            visualize_init(uh, eqn.x0, eqn.x1, save_fname=os.path.join(log_dir, "num_u_init.png"))

            uh = eqn.get_num_results(model=model, Qx=100, Qt=100, device=device)
            visualize(uh[:, :, 0], eqn.x0, eqn.x1, pinn.T, os.path.join(log_dir, "num_ur.png"))
            visualize(uh[:, :, 1], eqn.x0, eqn.x1, pinn.T, os.path.join(log_dir, "num_ui.png"))
            visualize(np.sqrt(np.square(uh).sum(2)), eqn.x0, eqn.x1, pinn.T, os.path.join(log_dir, "density.png"))
            visualize_mass(uh, pinn.T, eqn.x0, eqn.x1, save_fname=os.path.join(log_dir, "mass.png"))

            visualize_loss_curves(loss_total_records, x1=nIter, save_fname=os.path.join(log_loss_dir, "total.png"), scale="log")
            visualize_loss_curves(loss_pde_records, x1=nIter, save_fname=os.path.join(log_loss_dir, "pde.png"), scale="log")
            visualize_loss_curves(loss_boundary_records, x1=nIter, save_fname=os.path.join(log_loss_dir, "boundary.png"), scale="log")
            visualize_loss_curves(loss_initial_records, x1=nIter, save_fname=os.path.join(log_loss_dir, "initial.png"), scale="log")

            if model_name == "wkb-gn":
                # visualize_multloss_curves([loss_total_records, loss0_total_records, loss1_total_records], labels=["0", "1", "2"], x1=nIter, save_fname=os.path.join(log_loss_dir, "total_mult.png"), if_log=True)
                # visualize_multloss_curves([loss_pde_records, loss0_pde_records, loss1_pde_records], labels=["0", "1", "2"], x1=nIter, save_fname=os.path.join(log_loss_dir, "pde_mult.png"), if_log=True)
                # visualize_multloss_curves([loss_boundary_records, loss0_boundary_records, loss1_boundary_records], labels=["0", "1", "2"], x1=nIter, save_fname=os.path.join(log_loss_dir, "boundary_mult.png"), if_log=True)
                # visualize_multloss_curves([loss_initial_records, loss0_initial_records, loss1_initial_records], labels=["0", "1", "2"], x1=nIter, save_fname=os.path.join(log_loss_dir, "initial_mult.png"), if_log=True)
                visualize_multloss_curves([loss_total_records, loss0_total_records], labels=["0", "1"], x1=nIter, save_fname=os.path.join(log_loss_dir, "total_mult.png"), if_log=True)
                visualize_multloss_curves([loss_pde_records, loss0_pde_records], labels=["0", "1"], x1=nIter, save_fname=os.path.join(log_loss_dir, "pde_mult.png"), if_log=True)
                visualize_multloss_curves([loss_boundary_records, loss0_boundary_records], labels=["0", "1"], x1=nIter, save_fname=os.path.join(log_loss_dir, "boundary_mult.png"), if_log=True)
                visualize_multloss_curves([loss_initial_records, loss0_initial_records], labels=["0", "1"], x1=nIter, save_fname=os.path.join(log_loss_dir, "initial_mult.png"), if_log=True)


                visualize_loss_curves(loss0_total_records - loss_total_records, x1=nIter, save_fname=os.path.join(log_loss_dir, "total_diff.png"), scale="symlog")
                visualize_loss_curves(loss0_pde_records - loss_pde_records, x1=nIter, save_fname=os.path.join(log_loss_dir, "pde_diff.png"), scale="symlog")
                visualize_loss_curves(loss0_boundary_records - loss_boundary_records, x1=nIter, save_fname=os.path.join(log_loss_dir, "boundary_diff.png"), scale="symlog")
                visualize_loss_curves(loss0_initial_records - loss_initial_records, x1=nIter, save_fname=os.path.join(log_loss_dir, "initial_diff.png"), scale="symlog")

            visualize_loss_curves(grad, x1=nIter, save_fname=os.path.join(log_loss_dir, "grad.png"), scale="log")

            if model_name == "wkb-n":
                visualize_diff_curves(pinn.model.alpha_diff_history, x1=nIter, save_fname=os.path.join(log_loss_dir, "alpha_diff.png"), if_log=True)
                visualize_diff_curves(pinn.model.ham_min, x1=nIter, save_fname=os.path.join(log_loss_dir, "ham_min.png"), if_log=True)
                visualize_diff_curves(pinn.model.ham_max, x1=nIter, save_fname=os.path.join(log_loss_dir, "ham_max.png"), if_log=True)

            t0 = time.time()

        if (it + 1) % (nIter * 3 // 4) == 0:
            pinn.opt.param_groups[0]['lr'] /= 4

    np.save(os.path.join(log_loss_dir, "total.npy"), np.array(loss_total_records))
    np.save(os.path.join(log_loss_dir, "pde.npy"), np.array(loss_pde_records))
    np.save(os.path.join(log_loss_dir, "boundary.npy"), np.array(loss_boundary_records))
    np.save(os.path.join(log_loss_dir, "initial.npy"), np.array(loss_initial_records))

    # # LBFGS training
    # while pinn.lbfgs_step < pinn.lbfgs_total:
    #     pinn.opt_lbfgs.step(pinn.lbfgs_closure)

    if model_name == "wkb-gn":
        pinn.model.mode = "inference"

    uh = eqn.get_num_init_results(pinn.model, Qx=30, device=device)
    visualize_init(uh, eqn.x0, eqn.x1, save_fname=os.path.join(log_dir, "num_init.png"))

    uh = eqn.get_num_results(model, Qx=100, Qt=100, device=device)
    visualize(uh[:, :, 0], eqn.x0, eqn.x1, pinn.T, os.path.join(log_dir, "num_ur.png"))
    visualize(uh[:, :, 1], eqn.x0, eqn.x1, pinn.T, os.path.join(log_dir, "num_ui.png"))
    visualize(np.sqrt(np.square(uh).sum(2)), eqn.x0, eqn.x1, pinn.T, os.path.join(log_dir, "density.png"))
    visualize_mass(uh, pinn.T, eqn.x0, eqn.x1, save_fname=os.path.join(log_dir, "mass.png"))

    np.save(os.path.join(log_dir, "uh.npy"), uh)

if __name__ == "__main__":
    main()    
