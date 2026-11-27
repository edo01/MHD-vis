"""Build the viewer bundle: one JSON with base64 typed arrays.

Everything is shipped as Fourier coefficients on a radial grid; the viewer
synthesises real space itself, so the bundle stays a few MB.

  geometry  R (cos), Z (sin), V (sin) and their s-derivatives, mode list K
  equil.    |B|, |sqrt g| as cosine series (fitted here), 1D profiles
  grid      nodes, Gauss points, per-harmonic radial presence (mode window)
  solution  per eigenfunction, per variable: complex X_mn(s), int16 + row scale
"""
import base64
import json
import os

import numpy as np

from .equilibrium import Synth, fit_cos
from .readers import (read_cotrans0, read_meshlist, read_eigval, read_eigfun,
                      eigfun_indices)


def _arr(a, dtype="f32"):
    a = np.ascontiguousarray(a)
    if dtype == "f32":
        b = a.astype("<f4").tobytes()
    elif dtype == "i16":
        b = a.astype("<i2").tobytes()
    elif dtype == "i32":
        b = a.astype("<i4").tobytes()
    return dict(dtype=dtype, shape=list(a.shape), b64=base64.b64encode(b).decode())


def _quant(X):
    """complex (H, S) -> (re int16, im int16, scale f32 per row)."""
    sc = np.maximum(np.abs(X.real).max(1), np.abs(X.imag).max(1))
    sc[sc == 0] = 1
    q = 32767 / sc[:, None]
    return np.round(X.real * q), np.round(X.imag * q), sc


def _runs(mask):
    """contiguous True runs of a 1D bool array -> list of [i0, i1] inclusive."""
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return np.stack([np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1], 1).tolist()


def build(cotrans0, castor_dir, out_num, meshlist=None, eig=None,
          geo_tol=1e-6, geo_stride=2, sol_tol=1e-4, field_tol=1e-5, nrad_eq=170, title=None,
          raw=None):
    """raw: dict(slots=..., nglp=, icompl=, hcubic=, modus=) to reconstruct the
    eigenfunctions from eigfun_<out_num> instead of the rre*/rim* files."""
    eq = read_cotrans0(cotrans0)
    sse = eq["sse"]
    nodes = read_meshlist(meshlist) if meshlist else eq["ss"]
    evals = []
    ev_path = os.path.join(castor_dir, f"eigval_{out_num}")
    if os.path.exists(ev_path):
        evals = read_eigval(ev_path)
    if raw is not None:
        from .eigvec import read_eigfun_raw, reconstruct
        efs = {}
        for i, x in read_eigfun_raw(os.path.join(castor_dir, f"eigfun_{out_num}")):
            if eig is None or i in eig:
                efs[i] = reconstruct(x, nodes, sse, raw["slots"], nglp=raw["nglp"],
                                     icompl=raw["icompl"], hcubic=raw["hcubic"],
                                     modus=raw["modus"])
    else:
        idxs = eigfun_indices(castor_dir, out_num) if eig is None else list(eig)
        efs = {i: read_eigfun(castor_dir, out_num, i) for i in idxs}

    # radial grid: the eigenfunction grid (a subset of the Gauss grid)
    if efs:
        S = next(iter(efs.values()))["s"]
    else:
        S = sse[::2]
    kS = np.array([np.argmin(np.abs(sse - s)) for s in S])
    if np.abs(sse[kS] - S).max() > 1e-6:
        raise ValueError("eigenfunction grid is not on the COTRANS Gauss grid")

    # --- geometry modes: union of significant (m, n)
    def sig(name, part):
        a = np.abs(eq[name + part]).max(0)
        return a > geo_tol * max(a.max(), 1e-300)
    keep = sig("R", "c") | sig("Z", "s") | sig("V", "s") | sig("R", "s") | sig("Z", "c")
    ni, mi = np.nonzero(keep)
    K_m, K_n = eq["m"][mi], eq["n"][ni]
    kG = np.unique(np.concatenate([kS[::geo_stride], kS[-1:]]))
    geo = {}
    for name in ("R", "Z", "V", "dsR", "dsZ", "dsV"):
        geo[name + "c"] = eq[name + "c"][kG][:, ni, mi]
        geo[name + "s"] = eq[name + "s"][kG][:, ni, mi]
    stell_sym = all(np.abs(geo[x]).max() == 0 for x in ("Rs", "Zc", "Vc"))
    if stell_sym:
        for x in ("Rs", "Zc", "Vc", "dsRs", "dsZc", "dsVc"):
            geo.pop(x)

    # --- |B|, sqrt g on a coarser radial set, fitted as cosine series
    kE = np.unique(np.round(np.linspace(1, len(sse) - 1, nrad_eq)).astype(int))
    nu, nv = 2 * eq["mpol"] + 8, 2 * eq["ntor"] + 4
    u = np.arange(nu) / nu
    v = np.arange(nv) / nv / eq["nfp"]
    syn = Synth(eq, u, v)
    fits = {"modB": [], "sqrtg": []}
    for k in kE:
        q = syn.surface(k)
        for f, val in (("modB", q["modB"]), ("sqrtg", np.abs(q["sqrtg"]))):
            fm, fn, c = fit_cos(val, eq["nfp"], eq["mpol"], eq["ntor"])
            fits[f].append(c)
    fields = {}
    for f, rows in fits.items():
        C = np.array(rows)
        a = np.abs(C).max(0)
        sel = a > field_tol * a.max()
        fields[f] = dict(m=fm[sel].tolist(), n=fn[sel].tolist(), c=_arr(C[:, sel]))
    eq_s = sse[kE]

    # --- profiles on the Gauss grid (subsampled)
    kP = np.unique(np.round(np.linspace(0, len(sse) - 1, 400)).astype(int))
    prof = {p: eq[p][kP].tolist() for p in
            ("iota", "pres", "jpol", "itor", "ftor", "fpol")}
    prof["s"] = sse[kP].tolist()

    # --- solutions
    sols = []
    for i, ef in efs.items():
        ev = next((e for e in evals if e[3] == i), None)
        H = len(ef["m"])
        present = ef["present"]
        mnanz_node = [int(present[:, np.argmin(np.abs(S - sn))].sum()) for sn in nodes]
        vars_ = {}
        for vname, X in ef["fields"].items():
            amp = np.abs(X).max(1)
            sel = np.flatnonzero(amp >= sol_tol * amp.max())
            re, im, sc = _quant(X[sel])
            vars_[vname] = dict(h=_arr(sel, "i32"), re=_arr(re, "i16"),
                                im=_arr(im, "i16"), scale=_arr(sc),
                                max=float(amp.max()))
        sols.append(dict(index=i,
                         growth=ev[0] if ev else None, freq=ev[1] if ev else None,
                         m=ef["m"].tolist(), n=ef["n"].tolist(),
                         window=[_runs(present[h]) for h in range(H)],
                         mnanz_node=mnanz_node, vars=vars_))

    bundle = dict(
        format="castor3d-viz/1",
        title=title or out_num, out_num=out_num, nfp=eq["nfp"],
        source=dict(cotrans=os.path.abspath(cotrans0), castor=os.path.abspath(castor_dir)),
        sfl=eq["sfl"], stell_sym=stell_sym,
        S=_arr(S), nodes=_arr(nodes), gauss=_arr(sse),
        geo=dict(s=_arr(sse[kG]), m=K_m.tolist(), n=K_n.tolist(), **{k: _arr(v) for k, v in geo.items()}),
        eq_s=_arr(eq_s), fields=fields, profiles=prof,
        eigenvalues=[dict(growth=e[0], freq=e[1], flag=e[2], index=e[3]) for e in evals],
        solutions=sols)
    return bundle


def write(bundle, path):
    with open(path, "w") as f:
        json.dump(bundle, f, separators=(",", ":"))
    return os.path.getsize(path)
