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
    ur = 4 / (np.exp(x) + np.exp(-x))
    ui = np.zeros_like(x)

    return (ur, ui)

def solve_nlse(x0: float=0.0, x1: float=1.0, T: float=0.1, Nx: int=100, Nt: int=100):

    x = np.linspace(x0, x1, num=Nx + 1, endpoint=True)
    dx = (x1 - x0) / Nx
    dt = T / Nt

    ur_t = list()
    ui_t = list()

    # initial condition
    ur, ui = initial_condition(x)

    ur_t.append(ur)
    ui_t.append(ui)

    vx = np.square(ur) + np.square(ui)

    t = 0

    dt_ = 1 / dt
    dxx_ = 1 / dx / dx / 4
    e = 1.0

    while t < T:
        Arr = np.zeros((Nx + 1, Nx + 1))
        Ari = np.zeros((Nx + 1, Nx + 1))
        Air = np.zeros((Nx + 1, Nx + 1))
        Aii = np.zeros((Nx + 1, Nx + 1))
        br = np.zeros((Nx + 1,))
        bi = np.zeros((Nx + 1,))

        # boundary condition
        Arr[0, 0] = 1
        Arr[0, Nx] = -1

        Arr[1, 0] = -dx
        Arr[1, 1] = dx
        Arr[1, Nx] = -dx
        Arr[1, Nx - 1] = dx

        Aii[0, 0] = 1
        Aii[0, Nx] = -1

        Aii[1, 0] = -dx
        Aii[1, 1] = dx
        Aii[1, Nx] = -dx
        Aii[1, Nx - 1] = dx

        # pde condition
        for k in range(1, Nx):
            Arr[1 + k, k] = dt_
            Ari[1 + k, k - 1] = dxx_
            Ari[1 + k, k] = e / 2 * vx[k] - 2 * dxx_
            Ari[1 + k, k + 1] = dxx_

            br[1 + k] = dt_ * ur[k] - e / 2 * vx[k] * ui[k] - dxx_ * (ui[k - 1] - 2 * ui[k] + ui[k + 1])

            Aii[1 + k, k] = dt_
            Air[1 + k, k - 1] = -dxx_
            Air[1 + k, k] = -e / 2 * vx[k] + 2 * dxx_
            Air[1 + k, k + 1] = -dxx_

            bi[1 + k] = dt_ * ui[k] + e / 2 * vx[k] * ur[k] + dxx_ * (ur[k - 1] - 2 * ur[k] + ur[k + 1])

        A = np.concatenate((np.concatenate((Arr, Ari), axis=1), np.concatenate((Air, Aii), axis=1)), axis=0)
        b = np.concatenate((br, bi), axis=0)

        x = np.linalg.solve(A, b)
        ur = x[:Nx + 1]
        ui = x[Nx + 1:]

        ur_t.append(ur)
        ui_t.append(ui)

        # update potential
        vx = np.square(ur) + np.square(ui)

        t += dt
        print(f"t = {t:.2e} done.")
        
    ur_t = np.stack(ur_t, axis=0)
    ui_t = np.stack(ui_t, axis=0)

    visualize(ur_t.transpose(), x0=x0, x1=x1, T=T, save_fname="./nlse_num_ur.png")
    visualize(ui_t.transpose(), x0=x0, x1=x1, T=T, save_fname="./nlse_num_ui.png")

if __name__ == "__main__":
    x0 = -5
    x1 = 5
    T = 1.57
    Nx = 1000
    Nt = 1000
    solve_nlse(x0, x1, T, Nx, Nt)