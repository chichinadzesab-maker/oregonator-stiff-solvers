"""
All numerical experiments of Project 2 (Oregonator IVP, RK4 vs BDF2).
Run:  python p2_chichinadze_saba_experiments.py        (from the code/ folder; ~2-4 min on a laptop)
Outputs: ../results/*.png (figures), ../results/*.csv (tables), ../results/log.txt
Deterministic: no randomness is used.
"""
import os, sys, time, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.dirname(__file__))
from p2_chichinadze_saba_model import make_rhs, equilibrium, PARAMS, U0
from p2_chichinadze_saba_methods import rk4, bdf2, R_rk4, bdf2_boundary

PFX = "p2_chichinadze_saba_"
RES = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RES, exist_ok=True)
LOG = open(os.path.join(RES, PFX + "log.txt"), "w")
plt.rcParams.update({"font.size": 10, "figure.dpi": 130, "savefig.bbox": "tight"})
C_RK, C_BDF, C_REF = "#1f77b4", "#d62728", "#555555"


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s); LOG.write(s + "\n"); LOG.flush()


def save(fig, name):
    fig.savefig(os.path.join(RES, PFX + name)); plt.close(fig)


F, J = make_rhs()
SCALE = np.array([1.0, 121.0, 0.32])   # max of |x|,|y|,|z| on the limit cycle (from E4)


def err(a, b):
    """Scaled max-norm difference used everywhere: max_i |a_i-b_i| / scale_i."""
    return np.max(np.abs(a - b) / SCALE)


# =====================================================================
# E0  Code verification on a manufactured solution (same system + forcing)
# =====================================================================
def E0_verification():
    log("\n=== E0 manufactured-solution verification (checks the code only) ===")
    ue = lambda t: np.array([0.3 + 0.1*np.sin(t), 1 + 0.5*np.cos(t), 0.2 + 0.1*np.sin(2*t)])
    due = lambda t: np.array([0.1*np.cos(t), -0.5*np.sin(t), 0.2*np.cos(2*t)])
    s = lambda t: due(t) - F(t, ue(t))
    Fm, Jm = make_rhs(forcing=s)
    T = 2.0
    rows = []
    hs_rk = 8e-4 / 2**np.arange(4)
    hs_bd = 1e-2 / 2**np.arange(6)
    for h in hs_rk:
        _, U, _ = rk4(Fm, 0, ue(0), T, h); rows.append(("RK4", h, err(U[-1], ue(T))))
    for h in hs_bd:
        _, U, _ = bdf2(Fm, Jm, 0, ue(0), T, h); rows.append(("BDF2", h, err(U[-1], ue(T))))
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    for m, c, p in [("RK4", C_RK, 4), ("BDF2", C_BDF, 2)]:
        H = np.array([r[1] for r in rows if r[0] == m]); E = np.array([r[2] for r in rows if r[0] == m])
        ax.loglog(H, E, "o-", color=c, label=m)
        ax.loglog(H, E[0]*(H/H[0])**p, "--", color=c, lw=0.8, label=f"slope {p}")
        obs = np.log2(E[:-1]/E[1:])
        log(m, "errors", E, "observed orders", np.round(obs, 2))
    ax.set_xlabel("step h (dimensionless time)"); ax.set_ylabel("scaled max error at T=2")
    ax.set_title("E0: manufactured solution"); ax.legend(fontsize=8)
    save(fig, "E0_verification.png")
    np.savetxt(os.path.join(RES, PFX + "E0_verification.csv"),
               np.array([[0 if r[0] == "RK4" else 1, r[1], r[2]] for r in rows]),
               delimiter=",", header="method(0=RK4,1=BDF2),h,error", comments="")


# =====================================================================
# E1/E2  Self-convergence on the Oregonator (no exact solution) + cost
# =====================================================================
def E1_selfconvergence():
    log("\n=== E1 self-convergence (step halving, Richardson) + E2 error vs cost ===")
    T = 10.0      # ~1.6 periods, contains the first relaxation spike (t~5)
    out = {}
    for name, hs, p, run in [
        ("RK4", 8e-4 / 2**np.arange(5), 4, lambda h: rk4(F, 0, U0, T, h, store_every=10**9)),
        ("BDF2", 1e-2 / 2**np.arange(7), 2, lambda h: bdf2(F, J, 0, U0, T, h, store_every=10**9)),
    ]:
        finals, costs, times = [], [], []
        for h in hs:
            a = time.perf_counter(); _, U, st = run(h); dt = time.perf_counter() - a
            finals.append(U[-1]); costs.append(st["nfev"] + 3 * st["njev"]); times.append(dt)
        finals = np.array(finals)
        d = np.array([err(finals[i], finals[i+1]) for i in range(len(hs)-1)])
        obs = np.log2(d[:-1] / d[1:])
        rich = d / (2**p - 1)          # Richardson estimate of the error of the finer solution
        log(name, "h:", hs); log(name, "|u_h-u_h/2|:", d); log(name, "observed order:", np.round(obs, 2))
        log(name, "Richardson err est (finer sol):", rich)
        log(name, "cost (f-evals, J counted as 3):", costs, "wall s:", np.round(times, 3))
        out[name] = dict(h=hs, d=d, obs=obs, rich=rich, cost=np.array(costs),
                         time=np.array(times), finals=finals)
    # independent check: SciPy Radau (different method, adaptive) -- not a reference
    s = solve_ivp(F, [0, T], U0, method="Radau", jac=J, rtol=1e-12, atol=1e-14)
    for name in out:
        log(f"independent check: |{name} finest - Radau(rtol 1e-12)| =", err(out[name]["finals"][-1], s.y[:, -1]))
    log("RK4 finest vs BDF2 finest:", err(out["RK4"]["finals"][-1], out["BDF2"]["finals"][-1]))

    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    for name, c, p in [("RK4", C_RK, 4), ("BDF2", C_BDF, 2)]:
        o = out[name]; H = o["h"][1:]
        axs[0].loglog(H, o["rich"], "o-", color=c, label=name)
        axs[0].loglog(H, o["rich"][0]*(H/H[0])**p, "--", color=c, lw=0.8, label=f"slope {p}")
        axs[1].loglog(o["cost"][1:], o["rich"], "o-", color=c, label=name)
    axs[0].set_xlabel("step h"); axs[0].set_ylabel("estimated error at T=10 (Richardson)")
    axs[0].set_title("E1: self-convergence"); axs[0].legend(fontsize=8)
    axs[1].set_xlabel("cost: RHS evaluations (+3 per Jacobian)"); axs[1].set_ylabel("estimated error")
    axs[1].set_title("E2: error vs cost"); axs[1].legend(fontsize=8)
    save(fig, "E1_E2_convergence_cost.png")
    with open(os.path.join(RES, PFX + "E1_E2_table.csv"), "w") as fh:
        fh.write("method,h,diff_to_half,observed_order,richardson_err,cost_fevals,wall_s\n")
        for name in out:
            o = out[name]
            for i in range(len(o["h"]) - 1):
                po = o["obs"][i-1] if i >= 1 else np.nan
                fh.write(f"{name},{o['h'][i+1]:.3e},{o['d'][i]:.3e},{po:.3f},{o['rich'][i]:.3e},"
                         f"{o['cost'][i+1]},{o['time'][i+1]:.3f}\n")
    return out


# =====================================================================
# E3  Linear stability: equilibrium, Jacobian along the cycle, step limits
# =====================================================================
def E3_stability():
    log("\n=== E3 stability ===")
    ueq = equilibrium(); lam_eq = np.linalg.eigvals(J(0, ueq))
    log("equilibrium", ueq, "eigenvalues", lam_eq)
    # reference trajectory on the limit cycle (Radau only to sample states)
    s = solve_ivp(F, [0, 40], U0, method="Radau", jac=J, rtol=1e-10, atol=1e-12, dense_output=True)
    tt = np.linspace(30, 40, 4000); UU = s.sol(tt)
    lams = np.concatenate([np.linalg.eigvals(J(0, UU[:, i])) for i in range(UU.shape[1])])
    rho = np.max(np.abs(lams)); log("max |lambda| on cycle:", rho, " min Re:", lams.real.min())
    log("stiffness ratio max|Re lam| / (1/period~6.2):", -lams.real.min() * 6.2)

    # RK4 frozen-Jacobian step limit: largest h with |R(h lam)|<=1 for all eigenvalues with Re<0
    neg = lams[lams.real < 0]
    def ok(h): return np.all(np.abs(R_rk4(h*neg)) <= 1 + 1e-12)
    lo, hi = 1e-6, 1e-2
    for _ in range(60):
        mid = 0.5*(lo+hi); lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    h_pred = lo; log("RK4 predicted step limit (linearization):", h_pred)

    # experiment: sweep h for RK4 on [0,40]
    hs = np.linspace(0.6*h_pred, 1.4*h_pred, 17); res = []
    for h in hs:
        _, U, st = rk4(F, 0, U0, 40, h, store_every=10**9)
        res.append(st["fail"])
    res = np.array(res)
    h_obs = hs[~res].max() if (~res).any() else np.nan
    log("RK4 sweep h:", np.round(hs, 6)); log("blow-up:", res.astype(int)); log("largest stable h observed:", h_obs)

    # figure: stability regions + scaled eigenvalues
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.8))
    X, Y = np.meshgrid(np.linspace(-5, 3, 500), np.linspace(-4, 4, 500)); Z = X + 1j*Y
    axs[0].contourf(X, Y, (np.abs(R_rk4(Z)) <= 1).astype(float), levels=[0.5, 1.5], colors=[C_RK], alpha=0.25)
    axs[0].contour(X, Y, np.abs(R_rk4(Z)), levels=[1], colors=[C_RK])
    bl = bdf2_boundary(np.linspace(0, 2*np.pi, 400))
    axs[0].plot(bl.real, bl.imag, color=C_BDF, label="BDF2 boundary (stable outside)")
    for h, mk, lab in [(h_pred, "k.", f"h λ, h={h_pred:.2e}"), (1.2*h_pred, "x", f"h λ, h={1.2*h_pred:.2e}")]:
        axs[0].plot((h*neg).real, (h*neg).imag, ".", ms=3, label=lab, color="k" if mk == "k." else "orange")
    axs[0].axhline(0, color="gray", lw=0.5); axs[0].axvline(0, color="gray", lw=0.5)
    axs[0].set_xlim(-5, 3); axs[0].set_ylim(-4, 4); axs[0].set_aspect("equal")
    axs[0].set_xlabel("Re(hλ)"); axs[0].set_ylabel("Im(hλ)")
    axs[0].set_title("E3: RK4 region (shaded) vs hλ on the cycle", fontsize=9); axs[0].legend(fontsize=6, loc="upper left")
    # instability and its removal: RK4 at 1.1 h_pred blows up; RK4 at 0.9 h_pred and BDF2 at 10x step fine
    h_bad, h_good = 1.15*h_pred, 0.9*h_pred
    t1, U1, st1 = rk4(F, 0, U0, 40, h_bad); t2, U2, _ = rk4(F, 0, U0, 40, h_good, store_every=5)
    t3, U3, _ = bdf2(F, J, 0, U0, 40, 10*h_pred)
    log(f"RK4 h={h_bad:.3e}: fail={st1['fail']} at t={t1[-1]:.3f}")
    axs[1].semilogy(t2, U2[:, 2], color=C_RK, label=f"RK4 h={h_good:.1e} (stable)")
    axs[1].semilogy(t3, U3[:, 2], "--", color=C_BDF, label=f"BDF2 h={10*h_pred:.1e}")
    tb = t1[:-1]; Ub = np.abs(U1[:-1, 2])
    axs[1].semilogy(tb, Ub, color="orange", label=f"RK4 h={h_bad:.1e} (blows up)")
    axs[1].set_ylim(1e-3, 1e3); axs[1].set_xlabel("t (dimensionless)"); axs[1].set_ylabel("|z| = [Ce(IV)] (scaled)")
    axs[1].set_title("instability and its removal", fontsize=9); axs[1].legend(fontsize=7)
    save(fig, "E3_stability.png")

    # where along the cycle is the stiffness?  rho(J) vs t
    rr = [np.max(np.abs(np.linalg.eigvals(J(0, UU[:, i])))) for i in range(0, UU.shape[1], 4)]
    fig, ax = plt.subplots(figsize=(6, 2.8)); ax2 = ax.twinx()
    ax.semilogy(tt[::4], rr, color="k", label="spectral radius ρ(J)")
    ax2.plot(tt, UU[0], color=C_BDF, lw=0.8, label="x")
    ax.set_xlabel("t (dimensionless)"); ax.set_ylabel("ρ(J)"); ax2.set_ylabel("x = [HBrO2] (scaled)")
    ax.set_title("E3: stiffness along the limit cycle", fontsize=9)
    save(fig, "E3_stiffness_along_cycle.png")
    json.dump(dict(h_pred=h_pred, h_obs=float(h_obs), rho=float(rho), eq=ueq.tolist(),
                   lam_eq=[str(l) for l in lam_eq]), open(os.path.join(RES, PFX + "E3_stability.json"), "w"), indent=1)
    return h_pred


# =====================================================================
# E4  Long-time behaviour: period, amplitude, positivity, phase portrait
# =====================================================================
def periods(t, z):
    zc = 0.5*(z.min() + z.max())
    i = np.where((z[:-1] < zc) & (z[1:] >= zc))[0]
    tc = t[i] + (zc - z[i]) * (t[i+1] - t[i]) / (z[i+1] - z[i])     # linear interpolation
    return np.diff(tc)


def E4_longtime(h_pred):
    log("\n=== E4 long-time behaviour (T=200, ~32 periods) ===")
    T = 200.0; rows = []
    cases = [("RK4", h, lambda h: rk4(F, 0, U0, T, h)) for h in [0.9*h_pred, 0.45*h_pred]] + \
            [("BDF2", h, lambda h: bdf2(F, J, 0, U0, T, h)) for h in [1e-1, 5e-2, 2e-2, 1e-2, 5e-3, 2.5e-3, 1.25e-3]]
    traj = {}
    for name, h, run in cases:
        a = time.perf_counter(); t, U, st = run(h); dt = time.perf_counter() - a
        if st["fail"]:
            log(f"{name} h={h:.2e}: FAILED at t={t[-1]:.3f} (Newton did not converge)")
            rows.append((name, h, np.nan, np.nan, np.nan, np.nan, -1, st["nfev"], dt)); continue
        m = t > 50
        P = periods(t[m], U[m, 2]); amp = U[m, 2].max() - U[m, 2].min()
        neg = (U < 0).any(); st.setdefault("fallbacks", 0)
        rows.append((name, h, P.mean() if len(P) else np.nan, P.std() if len(P) else np.nan,
                     amp, U[:, 0].min(), int(neg), st["nfev"], dt))
        log(f"{name} h={h:.2e}: period={rows[-1][2]:.5f}±{rows[-1][3]:.1e} amp_z={amp:.4f} "
            f"min x={U[:,0].min():.2e} negative={neg} nfev={st['nfev']} Newton-fallbacks={st['fallbacks']} t={dt:.1f}s")
        traj[(name, h)] = (t, U)
    # Reference period: RK4 (order 4) at the finer step; the two RK4 runs must agree.
    rk = [r for r in rows if r[0] == "RK4"]
    P_ref = rk[1][2]
    log(f"RK4 periods: {rk[0][2]:.9f} (h={rk[0][1]:.2e}), {rk[1][2]:.9f} (h={rk[1][1]:.2e}); "
        f"difference {abs(rk[0][2]-rk[1][2]):.1e}")
    pb = [r for r in rows if r[0] == "BDF2" and r[6] >= 0]
    P_rich = pb[-1][2] + (pb[-1][2] - pb[-2][2]) / 3      # Richardson, order 2
    log(f"BDF2 period Richardson-extrapolated: {P_rich:.9f}; |P_rich - P_RK4| = {abs(P_rich-P_ref):.1e}")
    Pe_all = [abs(r[2] - P_ref) for r in pb]
    log("BDF2 period errors vs RK4:", ", ".join(f"h={r[1]:.2e}: {e:.2e}" for r, e in zip(pb, Pe_all)))
    log("BDF2 observed order of period error:", np.round(np.log2(np.array(Pe_all[1:-1]) / np.array(Pe_all[2:])) /
        np.log2(np.array([pb[i][1] / pb[i+1][1] for i in range(1, len(pb)-1)])), 2))
    with open(os.path.join(RES, PFX + "E4_longtime.csv"), "w") as fh:
        fh.write("method,h,period_mean,period_std,amplitude_z,min_x,negative_values,nfev,wall_s\n")
        for r in rows: fh.write(",".join(str(v) for v in r) + "\n")

    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
    for (name, h), (t, U) in traj.items():
        if (name, h) in [("RK4", 0.45*h_pred), ("BDF2", 5e-2), ("BDF2", 2.5e-3)]:
            c = C_RK if name == "RK4" else (C_BDF if h < 1e-2 else "orange")
            m = t > 150
            axs[0].semilogx(np.abs(U[m, 0]), U[m, 2], color=c, lw=0.9, label=f"{name} h={h:.1e}")
            m2 = (t > 180)
            axs[1].plot(t[m2], U[m2, 2], color=c, lw=0.9, label=f"{name} h={h:.1e}")
    axs[0].plot(*equilibrium()[[0, 2]], "k*", label="unstable equilibrium")
    axs[0].set_xlabel("|x| = [HBrO2] (scaled, log)"); axs[0].set_ylabel("z = [Ce(IV)] (scaled)")
    axs[0].set_title("limit cycle (t∈[150,200])", fontsize=9); axs[0].legend(fontsize=7)
    axs[1].set_xlabel("t"); axs[1].set_ylabel("z"); axs[1].set_title("phase drift at t≈200", fontsize=9)
    axs[1].legend(fontsize=7)
    H = np.array([r[1] for r in pb]); Pe = np.abs(np.array([r[2] for r in pb]) - P_ref)
    axs[2].loglog(H, Pe, "o-", color=C_BDF, label="BDF2 |period − RK4 period|")
    axs[2].loglog(H, Pe[-1]*(H/H[-1])**2, "--", color=C_BDF, lw=0.8, label="slope 2")
    axs[2].set_xlabel("step h"); axs[2].set_ylabel("period error"); axs[2].set_title("BDF2 period error (ref.: RK4 period)", fontsize=9)
    axs[2].legend(fontsize=7)
    save(fig, "E4_longtime.png")

# =====================================================================
# E5  Tested explanation of the BDF2 positivity loss
#     Hypothesis: negativity comes from the BDF2 history term
#     c = (4 u_n - u_{n-1})/3, which is < 0 when a component drops by more
#     than a factor 4 in one step (across the relaxation spike).
#     Test 1: implicit Euler (history term = u_n >= 0) at the same h stays positive.
#     Test 2: count steps with negative history term in the BDF2 run.
# =====================================================================
def E5_positivity():
    log("\n=== E5 tested explanation of BDF2 positivity loss ===")
    from p2_chichinadze_saba_methods import _newton
    for h in [2e-2, 5e-2]:
        # implicit Euler
        n = int(round(200 / h)); u = U0.copy(); st = dict(nfev=0, njev=0, nlu=0, newton_it=0)
        mn = u.copy(); ok = True
        for k in range(n):
            u, ok = _newton(F, J, (k + 1) * h, u, h, u, st, u_safe=u)
            if not ok: break
            mn = np.minimum(mn, u)
        log(f"implicit Euler h={h:.0e}: " + (f"min (x,y,z) = {mn}" if ok else f"Newton FAILED at t={k*h:.2f}"))
        # BDF2: negative history terms
        t, U, stb = bdf2(F, J, 0, U0, 200, h)
        c = (4 * U[1:-1] - U[:-2]) / 3
        negc = (c < 0).any(axis=1); negu = (U[2:] < 0).any(axis=1)
        log(f"BDF2 h={h:.0e}: steps with negative history term: {negc.sum()}, "
            f"steps with negative solution: {negu.sum()}, of which preceded by negative history term: "
            f"{(negu & negc).sum()}")


# =====================================================================
if __name__ == "__main__":
    t0 = time.time()
    log("Oregonator parameters:", PARAMS, "u0:", U0)
    E0_verification()
    E1_selfconvergence()
    hp = E3_stability()
    E4_longtime(hp)
    E5_positivity()
    log(f"\nTotal run time: {time.time()-t0:.1f} s")
