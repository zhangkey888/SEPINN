#!-*- coding:utf-8 -*-

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("agg")

EPS = 0.1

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
    rad = np.exp(-25 * np.square(x - 0.5))
    the = -1 / 5 * np.log(np.exp(5 * (x - 0.5)) + np.exp(-5 * (x - 0.5)))

    ur = rad * np.cos(the / EPS)
    ui = rad * np.sin(the / EPS)

    return (ur, ui)

def solve_lse(x0: float=0.0, x1: float=1.0, T: float=0.1, Nx: int=100, Nt: int=100):

    x = np.linspace(x0, x1, num=Nx + 1, endpoint=True)
    dx = (x1 - x0) / Nx
    dt = T / Nt

    vx = np.empty_like(x)
    vx.fill(10.0)

    ur_t = list()
    ui_t = list()

    # initial condition
    ur, ui = initial_condition(x)

    ur_t.append(ur)
    ui_t.append(ui)

    t = 0

    dt_ = EPS / dt
    dxx_ = EPS * EPS / dx / dx / 4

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
            Ari[1 + k, k] = -1 / 2 * vx[k] - 2 * dxx_
            Ari[1 + k, k + 1] = dxx_

            br[1 + k] = dt_ * ur[k] + 1 / 2 * vx[k] * ui[k] - dxx_ * (ui[k - 1] - 2 * ui[k] + ui[k + 1])

            Aii[1 + k, k] = dt_
            Air[1 + k, k - 1] = -dxx_
            Air[1 + k, k] = 1 / 2 * vx[k] + 2 * dxx_
            Air[1 + k, k + 1] = -dxx_

            bi[1 + k] = dt_ * ui[k] - 1 / 2 * vx[k] * ur[k] + dxx_ * (ur[k - 1] - 2 * ur[k] + ur[k + 1])

        A = np.concatenate((np.concatenate((Arr, Ari), axis=1), np.concatenate((Air, Aii), axis=1)), axis=0)
        b = np.concatenate((br, bi), axis=0)

        x = np.linalg.solve(A, b)
        ur = x[:Nx + 1]
        ui = x[Nx + 1:]

        ur_t.append(ur)
        ui_t.append(ui)

        t += dt
        print(f"t = {t:.2e} done.")
        
    ur_t = np.stack(ur_t, axis=0)
    ui_t = np.stack(ui_t, axis=0)
    rho_t = np.square(ur_t) + np.square(ui_t)

    visualize(ur_t.transpose(), x0=x0, x1=x1, T=T, save_fname="./num_ur.png")
    visualize(ui_t.transpose(), x0=x0, x1=x1, T=T, save_fname="./num_ui.png")
    visualize(rho_t.transpose(), x0=x0, x1=x1, T=T, save_fname="./num_rho.png")

if __name__ == "__main__":
    x0 = 0
    x1 = 1
    T = 0.1
    Nx = 200
    Nt = 200
    solve_lse(x0, x1, T, Nx, Nt)