import numpy as np
from scipy.integrate import solve_ivp

def run_mcc(params, t_eval):
    p0   = params["p0"];  pc0  = params["pc0"];  m = params["m"]
    lmb  = params["lmb"]; kappa= params["kappa"]; N = params["N"]
    T    = params["T"];   nu   = params["nu"];   drain = params["drain"]

    if p0 >= pc0:
        pc0 = p0
    v0 = N - lmb*np.log(pc0) + kappa*np.log(pc0/p0)
    y0 = np.array([0.0, p0, 0.0, v0, pc0, 0.0], dtype=float)  # [ep, p, q, v, pc, u]

    def rhs(t, y):
        ep, p, q, v, pc_state, u = y
        eps = 1e-12
        p = max(p, eps)
        pc_trial = (q*q + (m*m)*(p*p)) / (p*(m*m))
        elastic = pc_trial < pc_state
        K = v * p / kappa
        G = K * 3.0*(1.0 - 2.0*nu) / (2.0 + 2.0*nu)
        n = q / p
        denomB = m*m - n*n
        if abs(denomB) < eps:
            denomB = eps if denomB >= 0 else -eps
        A = (lmb - kappa) / (v * p * (m*m + n*n))
        B = m*m - n*n
        C = 2.0*n
        D = 2.0*n
        E = 4.0*(n*n) / denomB

        dep=dp=dq=dv=dpc=du=0.0
        if elastic and drain == 1:
            dep = G / K
            dp  = G
            dq  = 3.0*G
            dv  = (G)*(-kappa / p)
        elif elastic and drain == 0:
            dq  = 3.0*G
            du  = (3.0*G)/3.0
        else:
            denom = (A*E + A*D/3.0 + 1.0/(3.0*G))
            if abs(denom) < eps:
                denom = eps if denom >= 0 else -eps
            invd = 1.0/denom
            if drain == 1:
                dep = (1.0/K + A*B + 3.0*A*C) * ((invd)/3.0)
                dp  = (invd)/3.0
                dq  = invd
                dv  = ((kappa - lmb)/pc_state) * ((1.0 - (q*q)/((p*m)**2)) * dp + (2.0*q)/(p*(m*m)) * dq) + (-kappa/p) * dp
                dpc = (1.0 - (q*q)/((p*m)**2)) * dp + (2.0*q)/(p*(m*m)) * dq
            else:
                denom2 = (1.0/(3.0*G) - (A*D*A*C)/(A*B + 1.0/K) + A*E)
                if abs(denom2) < eps:
                    denom2 = eps if denom2 >= 0 else -eps
                dq  = 1.0/denom2
                dp  = -A*C * dq / (A*B + 1.0/K)
                dpc = (pc_state * kappa / (p * (lmb - kappa))) * (A*C * dq / (A*B + 1.0/K))
                du  = dq/3.0 - dp
        return [dep, dp, dq, dv, dpc, du]

    sol = solve_ivp(rhs, (0.0, 1.0), y0, t_eval=t_eval, rtol=1e-8, atol=1e-9)
    t = sol.t
    ep, p, q, v, pc, u = sol.y
    return t, ep, p, q, v, pc, u
