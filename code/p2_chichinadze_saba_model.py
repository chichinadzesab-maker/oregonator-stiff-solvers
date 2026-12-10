"""
Oregonator model of the Belousov-Zhabotinsky (BZ) oscillating reaction.

Source: R. J. Field, R. M. Noyes, J. Chem. Phys. 60 (1974) 1877-1884 (original model);
scaled three-variable form as in J. J. Tyson, "A quantitative account of oscillations,
bistability, and travelling waves in the Belousov-Zhabotinskii reaction", in
Oscillations and Traveling Waves in Chemical Systems (Field & Burger, eds.), Wiley 1985.

Scaled variables (all dimensionless, >= 0):
    x ~ [HBrO2]  (autocatalytic species, activator)
    y ~ [Br-]    (inhibitor)
    z ~ [Ce(IV)] (oxidized catalyst)
    t ~ dimensionless time

    eps  * x' = x(1 - x) + y(q - x)
    delta* y' = -q y - x y + f z
           z' = x - z

eps, delta << 1 are ratios of reaction time scales -> the system is stiff.
"""
import numpy as np

# Parameter set used throughout the study (q as in the scaled-Oregonator literature;
# eps, delta: representative small values giving a stiff relaxation oscillation)
PARAMS = dict(eps=4e-2, delta=4e-4, q=8e-4, f=1.0)
U0 = np.array([0.1, 0.1, 0.1])  # initial concentrations (scaled)


def make_rhs(eps=PARAMS["eps"], delta=PARAMS["delta"], q=PARAMS["q"], f=PARAMS["f"],
             forcing=None):
    """Return F(t,u) and its Jacobian J(t,u).
    forcing: optional s(t) added to the right-hand side (used ONLY for the
    manufactured-solution code verification)."""
    ie, idl = 1.0 / eps, 1.0 / delta

    def F(t, u):
        x, y, z = u
        r = np.array([(x * (1 - x) + y * (q - x)) * ie,
                      (-q * y - x * y + f * z) * idl,
                      x - z])
        if forcing is not None:
            r += forcing(t)
        return r

    def J(t, u):
        x, y, z = u
        return np.array([[(1 - 2 * x - y) * ie, (q - x) * ie, 0.0],
                         [-y * idl, -(q + x) * idl, f * idl],
                         [1.0, 0.0, -1.0]])
    return F, J


def equilibrium(q=PARAMS["q"], f=PARAMS["f"]):
    """Positive steady state: z*=x*, y*=f x*/(q+x*), x* root of (1-x)(q+x)+f(q-x)=0."""
    a, b, c = -1.0, 1 - q - f, q + f * q          # -x^2 + (1-q-f)x + q(1+f) = 0
    x = (-b - np.sqrt(b * b - 4 * a * c)) / (2 * a)
    return np.array([x, f * x / (q + x), x])
