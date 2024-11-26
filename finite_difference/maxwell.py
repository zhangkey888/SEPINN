#!-*- coding:utf-8 -*-

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("agg")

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

def initial_condition(x):
    E = np.exp(-100 * np.square(x - 1 / 2))
    B = np.exp(-100 * np.square(x - 1 / 2))

    return (E, B)

def solve_maxwell(x0: float=0.0, x1: float=1.0, T: float=0.1, Nx: int=100, Nt: int=100):

    x = np.linspace(x0, x1, num=Nx + 1, endpoint=True)
    dx = (x1 - x0) / Nx
    dt = T / Nt

    E_t = list()
    B_t = list()

    # initial condition
    E, B = initial_condition(x)

    E_t.append(E)
    B_t.append(B)

    t = 0

    c = 1.0
    dt_ = 1 / dt
    dx_ = c * c / 4 / dx

    while t < T:
        Aee = np.zeros((Nx + 1, Nx + 1))
        Aeb = np.zeros((Nx + 1, Nx + 1))
        Abe = np.zeros((Nx + 1, Nx + 1))
        Abb = np.zeros((Nx + 1, Nx + 1))
        be = np.zeros((Nx + 1,))
        bb = np.zeros((Nx + 1,))

        # boundary condition
        Aee[0, 0] = 1
        Aee[1, Nx] = 1

        Abb[0, 0] = -dx
        Abb[0, 1] = dx
        Abb[1, Nx - 1] = -dx
        Abb[1, Nx] = dx

        # pde condition
        for k in range(1, Nx):
            Aee[1 + k, k] = dt_
            Aeb[1 + k, k - 1] = dx_
            Aeb[1 + k, k + 1] = -dx_

            be[1 + k] = dt_ * E[k] + dx_ * (B[k + 1] - B[k - 1])
            
            Abb[1 + k, k] = dt_
            Abe[1 + k, k - 1] = dx_
            Abe[1 + k, k + 1] = -dx_

            bb[1 + k] = dt_ * B[k] + dx_ * (E[k + 1] - E[k - 1])

        A = np.concatenate((np.concatenate((Aee, Aeb), axis=1), np.concatenate((Abe, Abb), axis=1)), axis=0)
        b = np.concatenate((be, bb), axis=0)

        x = np.linalg.solve(A, b)
        E = x[:Nx + 1]
        B = x[Nx + 1:]

        E_t.append(E)
        B_t.append(B)

        t += dt
        print(f"t = {t:.2e} done.")
        
    E_t = np.stack(E_t, axis=0)
    B_t = np.stack(B_t, axis=0)

    visualize(E_t.transpose(), x0=x0, x1=x1, T=T, save_fname="./mw_num_E.png")
    visualize(B_t.transpose(), x0=x0, x1=x1, T=T, save_fname="./mw_num_B.png")

if __name__ == "__main__":
    x0 = 0
    x1 = 1
    T = 1.0
    Nx = 1000
    Nt = 1000
    solve_maxwell(x0, x1, T, Nx, Nt)