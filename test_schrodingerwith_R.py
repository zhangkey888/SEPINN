#!-*- coding:utf-8 -*-

import os
import torch
import argparse
import numpy as np
import matplotlib.pyplot as plt
import time
from typing import List
import copy  
from equations.LSE import LSE
from equations.NLSE import NLSE
from equations.AllenCahn import AllenCahn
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

def visualize_loss_diffs(loss_diff1: LossData, 
                        loss_diff2: LossData,
                        x1: int = 10000,
                        save_fname: str = "loss_diffs.png",
                        scale: str = "symlog") -> None:
    """
    绘制两条损失差异曲线（保持与visualize_loss_curves一致的风格）
    
    Parameters:
    -----------
    loss_diff1 : LossData
        第一个损失差异 (loss0_total_records - loss_total_records)
    loss_diff2 : LossData
        第二个损失差异 (loss1_total_records - loss0_total_records)
    x1 : int
        最大显示步数（自动截断）
    save_fname : str
        保存文件名
    scale : str
        坐标轴缩放类型（"symlog"/"log"/"linear"）
    """
    fig, ax = plt.subplots()
    fig.set_tight_layout(True)

    # 生成x轴数据（与原函数逻辑一致）
    x = np.arange(len(loss_diff1)) + 1
    x1 = min(x1, int(1.05 * len(loss_diff1)))
    
    # 绘制曲线（保持原风格的半透明+EMA线条）
    ax.plot(x, loss_diff1.val, color='#1f77b4', alpha=0.3, label='loss0-loss (raw)')
    ax.plot(x, loss_diff1.ema, color='#1f77b4', lw=2, label='loss0-loss (EMA)')
    
    ax.plot(x, loss_diff2.val, color='#ff7f0e', alpha=0.3, label='loss1-loss0 (raw)')
    ax.plot(x, loss_diff2.ema, color='#ff7f0e', lw=2, linestyle='--', label='loss1-loss0 (EMA)')

    # 坐标轴设置（字体大小与grid风格完全一致）
    ax.set_xlabel("Step", fontdict={"size": 16})
    ax.set_ylabel("Loss Difference", fontdict={"size": 16})
    ax.set_yscale(scale)
    ax.set_xlim(left=0, right=x1)
    ax.grid(True, linestyle=':', alpha=0.6)

    # 图例和保存（保持原dpi和清理方式）
    ax.legend(fontsize=10, framealpha=0.8)
    fig.savefig(save_fname, dpi=100)
    plt.clf(); plt.cla(); plt.close()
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
    parser.add_argument("--eps", type=float, default=0.1)
    parser.add_argument("--model", type=str, default="standard", choices=["standard", "wkb", "wkb-n", "standard-n", "wkb-gn"])
    parser.add_argument("--loss", type=str, default="cont-time-pinn", choices=["cont-time-pinn"])
    parser.add_argument("--T", type=float, default=0.1)
    parser.add_argument("--dim_h", type=int, default=56)
    parser.add_argument("--pde_bs", type=int, default=10000)
    parser.add_argument("--bd_bs", type=int, default=200)
    parser.add_argument("--init_bs", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--nIter", type=int, default=180000)
    parser.add_argument("--nIterwithR", type=int, default=20000)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--gpu_id", type=int, default=2)
    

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
    nIterwithR = args.nIterwithR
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

    elif eq_name == "AllenCahn":
        eqn = AllenCahn(epsilon=epsilon, T=T)
    else:
        raise NotImplementedError

    log_dir = f"logs/{eqn.info}/with_R/{model_name}-{loss_name}/dim_h={dim_h:d}-pde_bs={pde_bs:d}-bd_bs={bd_bs:d}-init_bs={init_bs:d}-nIter={nIter:d}-lr={args.lr:.2e}"

    if not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok = True)

    # visualize loss curves
    log_loss_dir = os.path.join(log_dir, "loss")
    if not os.path.exists(log_loss_dir):
        os.makedirs(log_loss_dir, exist_ok=True)
    
    if model_name == "standard":
        model = Standard(dim_hidden=dim_h,dim_out=eqn.dim_out, x0=eqn.x0, x1=eqn.x1, T=T)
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
    count1 =0
    count2 =0
    count3 =0
    count4 =0
    # 可选：备份优化器状态

    for it in range(nIter):
        # if it % 100 == 0:
        #     print(1)
        #     # model_state_backup = copy.deepcopy(pinn.model.net.state_dict())
        #     # optimizer_state_backup = copy.deepcopy(pinn.opt.state_dict())  
        #     # lr_candidates = [args.lr * (0.1 * i) for i in range(1, 11)] 
        #     # for lr in lr_candidates:
        #     #     pinn.model.net.load_state_dict(model_state_backup)
        #     #     pinn.opt.load_state_dict(optimizer_state_backup) 
        #     #     pinn.lr=lr
        #     #     loss_total, loss_pde, loss_bd, loss_init = pinn.train_step(inner_bs=pde_bs, bd_bs=bd_bs, init_bs=init_bs, time_slice=False)

        #     #     loss_total0, loss_pde0, loss_bd0, loss_init0 = pinn.collect_loss(inner_bs=pde_bs, bd_bs=bd_bs, init_bs=init_bs, time_slice=False)
        #     #     # pinn.model.fit_M(samples=1000)
                
        #     #     loss_total1, loss_pde1, loss_bd1, loss_init1 = pinn.collect_loss(inner_bs=pde_bs, bd_bs=bd_bs, init_bs=init_bs, time_slice=False)
        #     #     print(f"[it {it}], before backward: total = {loss_total.item():.4e}, pde = {loss_pde.item():.4e}, bd = {loss_bd.item():.4e}, init = {loss_init.item():.4e}")
        #     #     print(f"[it {it}], 梯度: total = {loss_total0.item() - loss_total.item():.4e}, pde = {loss_pde0.item() - loss_pde.item():.4e}, bd = {loss_bd0.item() - loss_bd.item():.4e}, init = {loss_init0.item() - loss_init.item():.4e}")
        #     #     print(f"[it {it}], before fit M: total = {loss_total0.item():.4e}, pde = {loss_pde0.item():.4e}, bd = {loss_bd0.item():.4e}, init = {loss_init0.item():.4e}")
        #     #     print(f"[it {it}], after fit M: total = {loss_total1.item():.4e}, pde = {loss_pde1.item():.4e}, bd = {loss_bd1.item():.4e}, init = {loss_init1.item():.4e}")
        #     #     print(f"[it {it}], 投影: total = {loss_total1.item() - loss_total0.item():.4e}, pde = {loss_pde1.item() - loss_pde0.item():.4e}, bd = {loss_bd1.item() - loss_bd0.item():.4e}, init = {loss_init1.item() - loss_init0.item():.4e}")
        #     #     log_content = f"[it {it}], lr={lr},梯度: total = {loss_total0.item() - loss_total.item():.4e},投影: total = {loss_total1.item() - loss_total0.item():.4e}\n"
        #     #     with open('log_不同学习率比较—sgd.txt', 'a') as f:  # 'a' 表示追加写入
        #     #         f.write(log_content)
        
        # else :   
        loss_total, loss_pde, loss_bd, loss_init = pinn.train_step(inner_bs=pde_bs, bd_bs=bd_bs, init_bs=init_bs, time_slice=False)

        loss_total0, loss_pde0, loss_bd0, loss_init0 = pinn.collect_loss(inner_bs=pde_bs, bd_bs=bd_bs, init_bs=init_bs, time_slice=False)
        #print(f"[it {it}], 梯度: total = {loss_total.item() - loss_total0.item():.4e}, pde = {loss_pde0.item() - loss_pde.item():.4e}, bd = {loss_bd0.item() - loss_bd.item():.4e}, init = {loss_init0.item() - loss_init.item():.4e}")
        if model_name == "wkb-gn" and it % 1 == 0:
            pinn.model.fit_M(samples=1000)

            loss_total1, loss_pde1, loss_bd1, loss_init1 = pinn.collect_loss(inner_bs=pde_bs, bd_bs=bd_bs, init_bs=init_bs, time_slice=False)

            loss1_total_records.add(loss_total1.item())
            loss1_pde_records.add(loss_pde1.item())
            loss1_boundary_records.add(loss_bd1.item())
            loss1_initial_records.add(loss_init1.item())

            print(f"[it {it}], before backward: total = {loss_total.item():.4e}, pde = {loss_pde.item():.4e}, bd = {loss_bd.item():.4e}, init = {loss_init.item():.4e}")
            print(f"[it {it}], 梯度: total = {loss_total0.item() - loss_total.item():.4e}, pde = {loss_pde0.item() - loss_pde.item():.4e}, bd = {loss_bd0.item() - loss_bd.item():.4e}, init = {loss_init0.item() - loss_init.item():.4e}")
            print(f"[it {it}], before fit M: total = {loss_total0.item():.4e}, pde = {loss_pde0.item():.4e}, bd = {loss_bd0.item():.4e}, init = {loss_init0.item():.4e}")
            print(f"[it {it}], after fit M: total = {loss_total1.item():.4e}, pde = {loss_pde1.item():.4e}, bd = {loss_bd1.item():.4e}, init = {loss_init1.item():.4e}")
            print(f"[it {it}], 投影: total = {loss_total1.item() - loss_total0.item():.4e}, pde = {loss_pde1.item() - loss_pde0.item():.4e}, bd = {loss_bd1.item() - loss_bd0.item():.4e}, init = {loss_init1.item() - loss_init0.item():.4e}")
            if (loss_total0.item() - loss_total.item()) <0:
                if loss_total1.item() - loss_total0.item()<0:
                    count1+=1
                else :
                    count2+=1
            else:
                if  loss_total1.item() - loss_total0.item()<0:
                    count3+=1
                else:
                    count4+=1
                       
            print(f"统计梯度和投影相关性：--{count1},-+{count2},+-{count3},++{count4}it{it}")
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

            print(f"[it {it + 1:d}: {t1 - t0:.2f}] hamiltonian = {loss_total_records.get_latest_value()-loss_pde_records.get_latest_value()-loss_boundary_records.get_latest_value()-loss_initial_records.get_latest_value()}, pde = {loss_pde_records.get_latest_value()}, boundary = {loss_boundary_records.get_latest_value()}, init = {loss_initial_records.get_latest_value()}")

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

                visualize_loss_diffs(
    loss_diff1=loss0_total_records - loss_total_records,
    loss_diff2=loss1_total_records - loss0_total_records,
    x1=nIter,
    save_fname=os.path.join(log_loss_dir, "combined_loss_diffs.png"),
    scale="symlog"
)
                visualize_loss_curves(loss0_total_records - loss_total_records, x1=nIter, save_fname=os.path.join(log_loss_dir, "total_diff.png"), scale="symlog")
                visualize_loss_curves(loss1_total_records - loss0_total_records, x1=nIter, save_fname=os.path.join(log_loss_dir, "total_diff1.png"), scale="symlog")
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


def main_two_stage():

    args = parse_args()

    device = torch.device(f"cuda:{args.gpu_id:d}") if args.cuda else torch.device("cpu")

    eq_name = args.eq
    epsilon = args.eps
    loss_name = args.loss
    T = args.T

    dim_h = args.dim_h
    pde_bs = args.pde_bs
    bd_bs = args.bd_bs
    init_bs = args.init_bs
    nIter = args.nIter
    nIterwithR = args.nIterwithR

    if eq_name == "LSE":
        eqn = LSE(epsilon=epsilon, T=T)
    elif eq_name == "NLSE":
        eqn = NLSE(dim_hidden=dim_h, T=T)
    elif eq_name == "AllenCahn":
        eqn = AllenCahn(epsilon=epsilon, T=T)
    else:
        raise NotImplementedError

    # =============== Stage 1: standard ===============
    stage1_dir = f"logs/{eqn.info}/two-stage-standard_withR925/{loss_name}/dim_h={dim_h:d}-pde_bs={pde_bs:d}-bd_bs={bd_bs:d}-init_bs={init_bs:d}-nIter={nIter:d}-lr={args.lr:.2e}"
    os.makedirs(os.path.join(stage1_dir, "loss"), exist_ok=True)

    model_s1  = WKB_gN(dim_hidden=dim_h, epsilon=epsilon, x0=eqn.x0, x1=eqn.x1, T=T, hamiltonian_fn=eqn.calc_hamiltonian_by_t, gap_step=1, M_fit_step=30).to(device)
    if loss_name == "cont-time-pinn":
        loss_handler_s1 = ContTimePinnLoss(eqn=eqn, model=model_s1)
    else:
        raise NotImplementedError
    pinn_s1 = PINN(eqn=eqn, model=model_s1, loss_handler=loss_handler_s1, T=T, lr=args.lr, cuda=args.cuda, gpu_id=args.gpu_id)

    loss_total_s1 = LossData(); loss_pde_s1 = LossData(); loss_bd_s1 = LossData(); loss_init_s1 = LossData(); grad_s1 = LossData()
    t0 = time.time()
    for it in range(nIter):
        loss_total, loss_pde, loss_bd, loss_init = pinn_s1.train_stage1(inner_bs=pde_bs, bd_bs=bd_bs, init_bs=init_bs, time_slice=False)
        loss_total_s1.add(loss_total.item()); loss_pde_s1.add(loss_pde.item()); loss_bd_s1.add(loss_bd.item()); loss_init_s1.add(loss_init.item())
        grad_s1.add(torch.square(pinn_s1.grad_out).mean().item())

        if (it + 1) % 100 == 0:
            t1 = time.time()
            print(f"[S1 it {it + 1:d}: {t1 - t0:.2f}] total = {loss_total_s1.get_latest_value()}, pde = {loss_pde_s1.get_latest_value()}, boundary = {loss_bd_s1.get_latest_value()}, init = {loss_init_s1.get_latest_value()}")
            uh = eqn.get_num_init_results(model=model_s1, Qx=100, device=device)
            visualize_init(uh, eqn.x0, eqn.x1, save_fname=os.path.join(stage1_dir, "num_u_init.png"))
            uh = eqn.get_num_results(model=model_s1, Qx=100, Qt=100, device=device)
            visualize(uh[:, :, 0], eqn.x0, eqn.x1, pinn_s1.T, os.path.join(stage1_dir, "num_ur.png"))
            visualize(uh[:, :, 1], eqn.x0, eqn.x1, pinn_s1.T, os.path.join(stage1_dir, "num_ui.png"))
            visualize(np.sqrt(np.square(uh).sum(2)), eqn.x0, eqn.x1, pinn_s1.T, os.path.join(stage1_dir, "density.png"))
            visualize_mass(uh, pinn_s1.T, eqn.x0, eqn.x1, save_fname=os.path.join(stage1_dir, "mass.png"))
            visualize_loss_curves(loss_total_s1, x1=nIter, save_fname=os.path.join(stage1_dir, "loss", "total.png"), scale="log")
            visualize_loss_curves(loss_pde_s1, x1=nIter, save_fname=os.path.join(stage1_dir, "loss", "pde.png"), scale="log")
            visualize_loss_curves(loss_bd_s1, x1=nIter, save_fname=os.path.join(stage1_dir, "loss", "boundary.png"), scale="log")
            visualize_loss_curves(loss_init_s1, x1=nIter, save_fname=os.path.join(stage1_dir, "loss", "initial.png"), scale="log")
            visualize_loss_curves(grad_s1, x1=nIter, save_fname=os.path.join(stage1_dir, "loss", "grad.png"), scale="log")
            t0 = time.time()

        if (it + 1) % (nIter * 3 // 4) == 0:
            pinn_s1.opt.param_groups[0]['lr'] /= 4

    np.save(os.path.join(stage1_dir, "loss", "total.npy"), np.array(loss_total_s1))
    np.save(os.path.join(stage1_dir, "loss", "pde.npy"), np.array(loss_pde_s1))
    np.save(os.path.join(stage1_dir, "loss", "boundary.npy"), np.array(loss_bd_s1))
    np.save(os.path.join(stage1_dir, "loss", "initial.npy"), np.array(loss_init_s1))
    uh = eqn.get_num_results(model_s1, Qx=100, Qt=100, device=device)
    np.save(os.path.join(stage1_dir, "uh.npy"), uh)

    # =============== Stage 2: wkb-gn ===============
    stage2_dir = f"logs/{eqn.info}/two-stage-wkb-gnwithR925/{loss_name}/dim_h={dim_h:d}-pde_bs={pde_bs:d}-bd_bs={bd_bs:d}-init_bs={init_bs:d}-nIterR={nIterwithR:d}-lr={args.lr:.2e}"
    os.makedirs(os.path.join(stage2_dir, "loss"), exist_ok=True)

    # model_s2 = WKB_gN(dim_hidden=dim_h, epsilon=epsilon, x0=eqn.x0, x1=eqn.x1, T=T, hamiltonian_fn=eqn.calc_hamiltonian_by_t, gap_step=1, M_fit_step=1).to(device)
    # model_s2.M = model_s2.M.to(device)

    # # 用阶段一的模型输出作为阶段二的初值：覆盖 exact_initial
    # def exact_initial_from_stage1(x: torch.Tensor):
    #     with torch.no_grad():
    #         x_ = x.to(device)
    #         t_ = torch.zeros_like(x_)
    #         u_ = model_s1.forward(x_, t_)
    #     return u_

    # eqn.exact_initial = exact_initial_from_stage1

    # if loss_name == "cont-time-pinn":
    #     loss_handler_s2 = ContTimePinnLoss(eqn=eqn, model=model_s2)
    # else:
    #     raise NotImplementedError
    # pinn_s2 = PINN(eqn=eqn, model=model_s2, loss_handler=loss_handler_s2, T=T, lr=args.lr, cuda=args.cuda, gpu_id=args.gpu_id)

    # 设置哈密顿量与归一化
    x = torch.linspace(eqn.x0, eqn.x1, steps=100).view(-1, 1)
    u0 = eqn.exact_initial(x).to(device).view(1, 100, -1)
    hamiltonian = eqn.calc_hamiltonian(u0, htype="mass")
    print(f"[Stage2] hamiltonian = {hamiltonian.item()}")
    model_s1.hamiltonian = hamiltonian
    model_s1.normalize = True

    model_s1.fit_M(samples=1000)

    loss_total_s2 = LossData(); loss_pde_s2 = LossData(); loss_bd_s2 = LossData(); loss_init_s2 = LossData(); grad_s2 = LossData()
    t0 = time.time()
    for it in range(nIterwithR):
        loss_total, loss_pde, loss_bd, loss_init = pinn_s1.train_stage2_fitm(inner_bs=pde_bs, bd_bs=bd_bs, init_bs=init_bs, time_slice=False)

        # loss_total0, loss_pde0, loss_bd0, loss_init0 = pinn_s1.collect_loss(inner_bs=pde_bs, bd_bs=bd_bs, init_bs=init_bs, time_slice=False)
        pinn_s1.model.fit_M(samples=1000)
        #loss_total1, loss_pde1, loss_bd1, loss_init1 = pinn_s2.collect_loss(inner_bs=pde_bs, bd_bs=bd_bs, init_bs=init_bs, time_slice=False)

        loss_total_s2.add(loss_total.item()); loss_pde_s2.add(loss_pde.item()); loss_bd_s2.add(loss_bd.item()); loss_init_s2.add(loss_init.item())
        grad_s2.add(torch.square(pinn_s1.grad_out).mean().item())

        if (it + 1) % 100 == 0:
            pinn_s1.model.mode = "inference"
            t1 = time.time()
            print(f"[S2 it {it + 1:d}: {t1 - t0:.2f}] total = {loss_total_s2.get_latest_value()}, pde = {loss_pde_s2.get_latest_value()}, boundary = {loss_bd_s2.get_latest_value()}, init = {loss_init_s2.get_latest_value()}")
            print(f"[S2 it {it + 1:d}] before backward: total = {loss_total.item():.4e}")
            # print(f"[S2 it {it + 1:d}] grad: total = {loss_total0.item() - loss_total.item():.4e}")
            # print(f"[S2 it {it + 1:d}] proj: total = {loss_total1.item() - loss_total0.item():.4e}")

            uh = eqn.get_num_init_results(model=model_s1, Qx=100, device=device)
            visualize_init(uh, eqn.x0, eqn.x1, save_fname=os.path.join(stage2_dir, "num_u_init_withR.png"))
            uh = eqn.get_num_results(model=model_s1, Qx=100, Qt=100, device=device)
            visualize(uh[:, :, 0], eqn.x0, eqn.x1, pinn_s1.T, os.path.join(stage2_dir, "num_ur_withR.png"))
            visualize(uh[:, :, 1], eqn.x0, eqn.x1, pinn_s1.T, os.path.join(stage2_dir, "num_ui_withR.png"))
            visualize(np.sqrt(np.square(uh).sum(2)), eqn.x0, eqn.x1, pinn_s1.T, os.path.join(stage2_dir, "density_withR.png"))
            visualize_mass(uh, pinn_s1.T, eqn.x0, eqn.x1, save_fname=os.path.join(stage2_dir, "mass_withR.png"))
            visualize_loss_curves(loss_total_s2, x1=nIterwithR, save_fname=os.path.join(stage2_dir, "loss", "total.png"), scale="log")
            visualize_loss_curves(loss_pde_s2, x1=nIterwithR, save_fname=os.path.join(stage2_dir, "loss", "pde_withR.png"), scale="log")
            visualize_loss_curves(loss_bd_s2, x1=nIterwithR, save_fname=os.path.join(stage2_dir, "loss", "boundary_withR.png"), scale="log")
            visualize_loss_curves(loss_init_s2, x1=nIterwithR, save_fname=os.path.join(stage2_dir, "loss", "initial_withR.png"), scale="log")
            visualize_loss_curves(grad_s2, x1=nIterwithR, save_fname=os.path.join(stage2_dir, "loss", "grad_withR.png"), scale="log")
            t0 = time.time()

        if (it + 1) % max(1, (nIterwithR * 3 // 4)) == 0:
            pinn_s1.opt_M.param_groups[0]['lr'] /= 4

    np.save(os.path.join(stage2_dir, "loss", "total.npy"), np.array(loss_total_s2))
    np.save(os.path.join(stage2_dir, "loss", "pde.npy"), np.array(loss_pde_s2))
    np.save(os.path.join(stage2_dir, "loss", "boundary.npy"), np.array(loss_bd_s2))
    np.save(os.path.join(stage2_dir, "loss", "initial.npy"), np.array(loss_init_s2))
    pinn_s1.model.mode = "inference"
    uh = eqn.get_num_results(model_s1, Qx=100, Qt=100, device=device)
    np.save(os.path.join(stage2_dir, "uh.npy"), uh)

# def main_two_stage_Monly():

#     args = parse_args()

#     device = torch.device(f"cuda:{args.gpu_id:d}") if args.cuda else torch.device("cpu")

#     eq_name = args.eq
#     epsilon = args.eps
#     loss_name = args.loss
#     T = args.T

#     dim_h = args.dim_h
#     pde_bs = args.pde_bs
#     bd_bs = args.bd_bs
#     init_bs = args.init_bs
#     nIter = args.nIter
#     nIterwithR = args.nIterwithR

#     if eq_name == "LSE":
#         eqn = LSE(epsilon=epsilon, T=T)
#     elif eq_name == "NLSE":
#         eqn = NLSE(dim_hidden=dim_h, T=T)
#     elif eq_name == "AllenCahn":
#         eqn = AllenCahn(epsilon=epsilon, T=T)
#     else:
#         raise NotImplementedError

#     # =============== Stage 1: standard ===============
#     stage1_dir = f"logs/{eqn.info}/two-stage-standard/{loss_name}/dim_h={dim_h:d}-pde_bs={pde_bs:d}-bd_bs={bd_bs:d}-init_bs={init_bs:d}-nIter={nIter:d}-lr={args.lr:.2e}"
#     os.makedirs(os.path.join(stage1_dir, "loss"), exist_ok=True)

#     model_s1 = Standard(dim_hidden=dim_h, dim_out=eqn.dim_out, x0=eqn.x0, x1=eqn.x1, T=T).to(device)
#     if loss_name == "cont-time-pinn":
#         loss_handler_s1 = ContTimePinnLoss(eqn=eqn, model=model_s1)
#     else:
#         raise NotImplementedError
#     pinn_s1 = PINN(eqn=eqn, model=model_s1, loss_handler=loss_handler_s1, T=T, lr=args.lr, cuda=args.cuda, gpu_id=args.gpu_id)

#     loss_total_s1 = LossData(); loss_pde_s1 = LossData(); loss_bd_s1 = LossData(); loss_init_s1 = LossData(); grad_s1 = LossData()
#     t0 = time.time()
#     for it in range(nIter):
#         loss_total, loss_pde, loss_bd, loss_init = pinn_s1.train_step(inner_bs=pde_bs, bd_bs=bd_bs, init_bs=init_bs, time_slice=False)
#         loss_total_s1.add(loss_total.item()); loss_pde_s1.add(loss_pde.item()); loss_bd_s1.add(loss_bd.item()); loss_init_s1.add(loss_init.item())
#         grad_s1.add(torch.square(pinn_s1.grad_out).mean().item())

#         if (it + 1) % 100 == 0:
#             t1 = time.time()
#             print(f"[S1 it {it + 1:d}: {t1 - t0:.2f}] total = {loss_total_s1.get_latest_value()}, pde = {loss_pde_s1.get_latest_value()}, boundary = {loss_bd_s1.get_latest_value()}, init = {loss_init_s1.get_latest_value()}")
#             uh = eqn.get_num_init_results(model=model_s1, Qx=100, device=device)
#             visualize_init(uh, eqn.x0, eqn.x1, save_fname=os.path.join(stage1_dir, "num_u_init.png"))
#             uh = eqn.get_num_results(model=model_s1, Qx=100, Qt=100, device=device)
#             visualize(uh[:, :, 0], eqn.x0, eqn.x1, pinn_s1.T, os.path.join(stage1_dir, "num_ur.png"))
#             visualize(uh[:, :, 1], eqn.x0, eqn.x1, pinn_s1.T, os.path.join(stage1_dir, "num_ui.png"))
#             visualize(np.sqrt(np.square(uh).sum(2)), eqn.x0, eqn.x1, pinn_s1.T, os.path.join(stage1_dir, "density.png"))
#             visualize_mass(uh, pinn_s1.T, eqn.x0, eqn.x1, save_fname=os.path.join(stage1_dir, "mass.png"))
#             visualize_loss_curves(loss_total_s1, x1=nIter, save_fname=os.path.join(stage1_dir, "loss", "total.png"), scale="log")
#             visualize_loss_curves(loss_pde_s1, x1=nIter, save_fname=os.path.join(stage1_dir, "loss", "pde.png"), scale="log")
#             visualize_loss_curves(loss_bd_s1, x1=nIter, save_fname=os.path.join(stage1_dir, "loss", "boundary.png"), scale="log")
#             visualize_loss_curves(loss_init_s1, x1=nIter, save_fname=os.path.join(stage1_dir, "loss", "initial.png"), scale="log")
#             visualize_loss_curves(grad_s1, x1=nIter, save_fname=os.path.join(stage1_dir, "loss", "grad.png"), scale="log")
#             t0 = time.time()

#         if (it + 1) % (nIter * 3 // 4) == 0:
#             pinn_s1.opt.param_groups[0]['lr'] /= 4

#     np.save(os.path.join(stage1_dir, "loss", "total.npy"), np.array(loss_total_s1))
#     np.save(os.path.join(stage1_dir, "loss", "pde.npy"), np.array(loss_pde_s1))
#     np.save(os.path.join(stage1_dir, "loss", "boundary.npy"), np.array(loss_bd_s1))
#     np.save(os.path.join(stage1_dir, "loss", "initial.npy"), np.array(loss_init_s1))
#     uh = eqn.get_num_results(model_s1, Qx=100, Qt=100, device=device)
#     np.save(os.path.join(stage1_dir, "uh.npy"), uh)

#     # =============== Stage 2: wkb-gn (only M tuning) ===============
#     stage2_dir = f"logs/{eqn.info}/two-stage-wkb-gn-Monly/{loss_name}/dim_h={dim_h:d}-pde_bs={pde_bs:d}-bd_bs={bd_bs:d}-init_bs={init_bs:d}-nIterR={nIterwithR:d}-lr={args.lr:.2e}"
#     os.makedirs(os.path.join(stage2_dir, "loss"), exist_ok=True)

#     model_s2 = WKB_gN(dim_hidden=dim_h, epsilon=epsilon, x0=eqn.x0, x1=eqn.x1, T=T, hamiltonian_fn=eqn.calc_hamiltonian_by_t, gap_step=1, M_fit_step=1).to(device)
#     model_s2.M = model_s2.M.to(device)

#     # 冻结大模型的所有参数（M 通过 fit_M 更新，不走梯度）
#     for param in model_s2.parameters():
#         param.requires_grad_(False)

#     # 用阶段一的模型输出作为阶段二的初值：覆盖 exact_initial
#     def exact_initial_from_stage1(x: torch.Tensor):
#         with torch.no_grad():
#             x_ = x.to(device)
#             t_ = torch.zeros_like(x_)
#             u_ = model_s1.forward(x_, t_)
#         return u_

#     eqn.exact_initial = exact_initial_from_stage1

#     if loss_name == "cont-time-pinn":
#         loss_handler_s2 = ContTimePinnLoss(eqn=eqn, model=model_s2)
#     else:
#         raise NotImplementedError
#     pinn_s2 = PINN(eqn=eqn, model=model_s2, loss_handler=loss_handler_s2, T=T, lr=args.lr, cuda=args.cuda, gpu_id=args.gpu_id)

#     # 设置哈密顿量与归一化
#     x = torch.linspace(eqn.x0, eqn.x1, steps=100).view(-1, 1)
#     u0 = eqn.exact_initial(x).to(device).view(1, 100, -1)
#     hamiltonian = eqn.calc_hamiltonian(u0, htype="mass")
#     print(f"[Stage2 Monly] hamiltonian = {hamiltonian.item():.2f}")
#     model_s2.hamiltonian = hamiltonian
#     model_s2.normalize = True

#     # 仅进行 M 的拟合：调用专用的反向传播分支，对 M 反向传播
#     loss_total_s2 = LossData(); loss_pde_s2 = LossData(); loss_bd_s2 = LossData(); loss_init_s2 = LossData(); grad_s2 = LossData()
#     t0 = time.time()
#     for it in range(nIterwithR):
#         # 梯度步（仅优化 M）
#         loss_total, loss_pde, loss_bd, loss_init = pinn_s2.train_step_M_only(inner_bs=pde_bs, bd_bs=bd_bs, init_bs=init_bs, time_slice=False)

#         # 记录损失
#         loss_total_s2.add(loss_total.item()); loss_pde_s2.add(loss_pde.item()); loss_bd_s2.add(loss_bd.item()); loss_init_s2.add(loss_init.item())
#         grad_s2.add(torch.square(pinn_s2.grad_out).mean().item() if pinn_s2.grad_out is not None else 0.0)

#         if (it + 1) % 100 == 0:
#             pinn_s2.model.mode = "inference"
#             t1 = time.time()
#             print(f"[S2 Monly it {it + 1:d}: {t1 - t0:.2f}] total = {loss_total_s2.get_latest_value()}, pde = {loss_pde_s2.get_latest_value()}, boundary = {loss_bd_s2.get_latest_value()}, init = {loss_init_s2.get_latest_value()}")
#             # 可选：显示一次基于采样的拟合效果（不改变优化器步）
#             loss_total0, _, _, _ = pinn_s2.collect_loss(inner_bs=pde_bs, bd_bs=bd_bs, init_bs=init_bs, time_slice=False)
#             pinn_s2.model.fit_M(samples=200)
#             loss_total1, _, _, _ = pinn_s2.collect_loss(inner_bs=pde_bs, bd_bs=bd_bs, init_bs=init_bs, time_slice=False)
#             print(f"[S2 Monly it {it + 1:d}] proj(sampling-fit_M): total = {loss_total1.item() - loss_total0.item():.4e}")

#             uh = eqn.get_num_init_results(model=model_s2, Qx=100, device=device)
#             visualize_init(uh, eqn.x0, eqn.x1, save_fname=os.path.join(stage2_dir, "num_u_init_withR.png"))
#             uh = eqn.get_num_results(model=model_s2, Qx=100, Qt=100, device=device)
#             visualize(uh[:, :, 0], eqn.x0, eqn.x1, pinn_s2.T, os.path.join(stage2_dir, "num_ur_withR.png"))
#             visualize(uh[:, :, 1], eqn.x0, eqn.x1, pinn_s2.T, os.path.join(stage2_dir, "num_ui_withR.png"))
#             visualize(np.sqrt(np.square(uh).sum(2)), eqn.x0, eqn.x1, pinn_s2.T, os.path.join(stage2_dir, "density_withR.png"))
#             visualize_mass(uh, pinn_s2.T, eqn.x0, eqn.x1, save_fname=os.path.join(stage2_dir, "mass_withR.png"))
#             visualize_loss_curves(loss_total_s2, x1=nIterwithR, save_fname=os.path.join(stage2_dir, "loss", "total.png"), scale="log")
#             visualize_loss_curves(loss_pde_s2, x1=nIterwithR, save_fname=os.path.join(stage2_dir, "loss", "pde_withR.png"), scale="log")
#             visualize_loss_curves(loss_bd_s2, x1=nIterwithR, save_fname=os.path.join(stage2_dir, "loss", "boundary_withR.png"), scale="log")
#             visualize_loss_curves(loss_init_s2, x1=nIterwithR, save_fname=os.path.join(stage2_dir, "loss", "initial_withR.png"), scale="log")
#             visualize_loss_curves(grad_s2, x1=nIterwithR, save_fname=os.path.join(stage2_dir, "loss", "grad_withR.png"), scale="log")
#             t0 = time.time()

#     np.save(os.path.join(stage2_dir, "loss", "total.npy"), np.array(loss_total_s2))
#     np.save(os.path.join(stage2_dir, "loss", "pde.npy"), np.array(loss_pde_s2))
#     np.save(os.path.join(stage2_dir, "loss", "boundary.npy"), np.array(loss_bd_s2))
#     np.save(os.path.join(stage2_dir, "loss", "initial.npy"), np.array(loss_init_s2))
#     pinn_s2.model.mode = "inference"
#     uh = eqn.get_num_results(model_s2, Qx=100, Qt=100, device=device)
#     np.save(os.path.join(stage2_dir, "uh.npy"), uh)

if __name__ == "__main__":
    main_two_stage()    
