"""
The two methods compared in this project, both written from scratch (fixed step):

1. RK4  - classical explicit 4-stage Runge-Kutta, order 4.
          Stability function R(z) = 1 + z + z^2/2 + z^3/6 + z^4/24 (bounded region,
          real-axis limit z ~ -2.785) -> step limited by stiffness.
2. BDF2 - 2-step backward differentiation formula, order 2, A-stable
          (Dahlquist's second barrier: order 2 is the maximum for A-stable LMMs).
          u_{n+1} - 4/3 u_n + 1/3 u_{n-1} = 2/3 h F(t_{n+1}, u_{n+1})
          Started with one trapezoidal-rule step (order 2, so global order is kept).
          Implicit equations solved by simplified Newton (Jacobian frozen per step).

Each solver returns (t, U, stats) where stats counts RHS evaluations, Jacobian
evaluations, linear solves and Newton failures: the cost measures used in the study.
"""
import numpy as np


def rk4(F, t0, u0, T, h, store_every=1, blowup=1e8):
    n = int(round((T - t0) / h))
    u = np.array(u0, float)
    ts, us = [t0], [u.copy()]
    t = t0
    for k in range(n):
        k1 = F(t, u)
        k2 = F(t + h / 2, u + h / 2 * k1)
        k3 = F(t + h / 2, u + h / 2 * k2)
        k4 = F(t + h, u + h * k3)
        u = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t = t0 + (k + 1) * h
        if not np.all(np.isfinite(u)) or np.max(np.abs(u)) > blowup:
            ts.append(t); us.append(np.full_like(u, np.nan))
            return np.array(ts), np.array(us), dict(nfev=4 * (k + 1), njev=0, nlu=0,
                                                    fail=True, steps=k + 1)
        if (k + 1) % store_every == 0 or k == n - 1:
            ts.append(t); us.append(u.copy())
    return np.array(ts), np.array(us), dict(nfev=4 * n, njev=0, nlu=0, fail=False, steps=n)


def _newton(F, J, t, c, gh, u_guess, st, tol=1e-10, maxit=20, u_safe=None):
    """Solve G(u) = u - c - gh*F(t,u) = 0.
    Stage 1: simplified Newton (Jacobian frozen at the predictor) - cheap.
    Stage 2 (fallback, only if stage 1 fails): full Newton, Jacobian re-evaluated
    every iteration, restarted from u_safe (last accepted value).  Stage 2 is
    needed for large h across the relaxation spikes (see report, E4)."""
    st.setdefault("fallbacks", 0)
    I = np.eye(len(u_guess))
    for stage, start in ((1, u_guess), (2, u_safe if u_safe is not None else u_guess)):
        u = start.copy()
        M = I - gh * J(t, u); st["njev"] += 1
        for it in range(maxit if stage == 1 else 50):
            G = u - c - gh * F(t, u); st["nfev"] += 1
            if stage == 2 and it > 0:
                M = I - gh * J(t, u); st["njev"] += 1
            du = np.linalg.solve(M, -G); st["nlu"] += 1
            u = u + du
            if not np.all(np.isfinite(u)):
                break
            if np.max(np.abs(du) / (1.0 + np.abs(u))) < tol:
                st["newton_it"] += it + 1
                return u, True
        st["newton_it"] += it + 1
        if stage == 1:
            st["fallbacks"] += 1
    return u, False


def bdf2(F, J, t0, u0, T, h, store_every=1, tol=1e-10):
    n = int(round((T - t0) / h))
    st = dict(nfev=0, njev=0, nlu=0, newton_it=0, fail=False, steps=n)
    u_prev = np.array(u0, float)
    ts, us = [t0], [u_prev.copy()]
    # start-up: one trapezoidal step  u1 = u0 + h/2 (F0 + F1)
    F0 = F(t0, u_prev); st["nfev"] += 1
    u, ok = _newton(F, J, t0 + h, u_prev + h / 2 * F0, h / 2, u_prev + h * F0, st, tol, u_safe=u_prev)
    if (1 % store_every == 0) or n == 1:
        ts.append(t0 + h); us.append(u.copy())
    for k in range(1, n):
        t = t0 + (k + 1) * h
        c = 4.0 / 3.0 * u - 1.0 / 3.0 * u_prev
        guess = 2 * u - u_prev                      # linear extrapolation predictor
        u_new, ok = _newton(F, J, t, c, 2.0 / 3.0 * h, guess, st, tol, u_safe=u)
        if not ok:
            st["fail"] = True
            ts.append(t); us.append(np.full_like(u, np.nan))
            st["steps"] = k + 1
            return np.array(ts), np.array(us), st
        u_prev, u = u, u_new
        if (k + 1) % store_every == 0 or k == n - 1:
            ts.append(t); us.append(u.copy())
    return np.array(ts), np.array(us), st


# ---- stability functions (used for the stability-region figure) ----
def R_rk4(z):
    return 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24


def bdf2_boundary(theta):
    """Boundary locus of BDF2: z(theta) = rho(w)/sigma(w), w = e^{i theta}."""
    w = np.exp(1j * theta)
    return (w**2 - 4 / 3 * w + 1 / 3) / (2 / 3 * w**2)
