"""Real-space synthesis of the COTRANS equilibrium: x(s,u,v), metric, sqrt(g), |B|.

phi_cyl = 2 pi v + sum V_mn,  x = (R cos phi, R sin phi, Z),  u, v in [0, 1).
B = B^u e_u + B^v e_v (B^s = 0); B^u, B^v come from the file (contravariant,
u, v in [0, 1) units: cotrans/m1/lambda_m1.f90 'buu_up').
Checked on case000 rtor2: |sqrt(g) B^v| = |dPhi/ds| and |sqrt(g) B^u| =
|dPsi/ds| to ~1e-5 relative; sqrt(g) < 0 as in VMEC (signgs = -1).
"""
import numpy as np

TWOPI = 2 * np.pi


class Synth:
    """Fourier synthesis on a fixed (u, v) grid, all modes of the file."""

    def __init__(self, eq, u, v):
        self.eq = eq
        M, N = np.meshgrid(eq["m"], eq["n"])          # (N, M) like the tables
        self.m, self.n = M.ravel(), N.ravel()
        th = TWOPI * (self.m[:, None, None] * u[None, :, None]
                      + self.n[:, None, None] * v[None, None, :])
        self.c = np.cos(th).reshape(len(self.m), -1)
        self.s = np.sin(th).reshape(len(self.m), -1)
        self.shape = (len(u), len(v))
        self.v = v

    def __call__(self, k, name, deriv=None):
        a = self.eq[name + "c"][k].ravel()
        b = self.eq[name + "s"][k].ravel()
        if deriv is None:
            out = a @ self.c + b @ self.s
        else:
            w = TWOPI * (self.m if deriv == "u" else self.n)
            out = (w * b) @ self.c - (w * a) @ self.s
        return out.reshape(self.shape)

    def surface(self, k):
        R, Z, V = (self(k, x) for x in "RZV")
        Ru, Zu, Vu = (self(k, x, "u") for x in "RZV")
        Rv, Zv, Vv = (self(k, x, "v") for x in "RZV")
        Rs, Zs, Vs = (self(k, "ds" + x) for x in "RZV")
        phi = TWOPI * self.v[None, :] + V
        cp, sp = np.cos(phi), np.sin(phi)

        def evec(Ra, Za, pa):
            return np.stack([Ra * cp - R * sp * pa, Ra * sp + R * cp * pa, Za])
        es, eu, ev = evec(Rs, Zs, Vs), evec(Ru, Zu, Vu), evec(Rv, Zv, TWOPI + Vv)
        sqg = np.einsum("i...,i...->...", es, np.cross(eu, ev, axis=0))
        Bu, Bv = self(k, "Bu"), self(k, "Bv")
        modB = np.sqrt(((Bu * eu + Bv * ev) ** 2).sum(0))
        return dict(xyz=np.stack([R * cp, R * sp, Z]), R=R, Z=Z, phi=phi,
                    sqrtg=sqg, modB=modB, sqg_Bu=sqg * Bu, sqg_Bv=sqg * Bv)


def fit_cos(field, nfp, mmax, nmax):
    """Cosine coefficients of a stellarator-symmetric real field sampled on a
    uniform grid u_i = i/nu, v_j = j/(nfp nv) (one field period):
    f = sum F_mn cos 2 pi (m u + n v), n = nn * nfp.  -> (m, n, F)."""
    nu, nv = field.shape
    F = np.fft.fft2(field) / (nu * nv)
    ms, ns, cs = [], [], []
    for m in range(mmax + 1):
        for nn in range(-nmax, nmax + 1):
            if m == 0 and nn < 0:
                continue
            ms.append(m); ns.append(nn * nfp)
            cs.append(F[m % nu, nn % nv].real * (1 if m == 0 and nn == 0 else 2))
    return np.array(ms), np.array(ns), np.array(cs)
