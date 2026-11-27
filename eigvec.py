"""Harmonic profiles X_mn(s) straight from the raw eigenvector file `eigfun_<out_num>`.

Used when CASTOR3D did not write the xmgrace rre*/rim* files (they are only
written when diag/fourana flags the mode).  Port of diag/eigfuncp.f90:

  * eigfun file (solv/solver3.F90): newp, then per eigenvector its index and
    ndim3 list-directed complex numbers; the plasma part is the first ndim1.
  * DOF layout: dof = ia_start(j) + v*2*mnanz(j) + (k-1)*2 + h.
  * radial shapes: Hermite cubic, or the quadratic set of eigfuncp, per variable
    (modus 'full': rho, v2, v3, T, A1 quadratic and v1, A2, A3 cubic unless
    hcubic = 1, then all cubic).
  * icompl = 2: slot k (k <= mnanzh) is A_mn, slot k + mnanzh is B_mn, and the
    field is sum A e^{i theta} + B e^{-i theta} (diag/update_pert_fxsurf.f90),
    so B is stored here as harmonic (-m, -n).  (0,0) gets 0.5/icompl.

Only modespec = 'user' (same harmonic set at every radius) is supported.
"""
import re

import numpy as np

from .readers import VARS_FULL, VARS_SUBS

_CPLX = re.compile(rb"\(\s*([-+0-9.EeDd]+)\s*,\s*([-+0-9.EeDd]+)\s*\)")


def read_eigfun_raw(path):
    """-> list of (index, complex vector)."""
    with open(path, "rb") as f:
        txt = f.read()
    head = txt[:200].split()
    newp = int(head[0])
    vals = np.array(_CPLX.findall(txt), dtype=float)
    z = vals[:, 0] + 1j * vals[:, 1]
    ndim3 = len(z) // newp
    # indices: the integer line before each vector
    idx = [int(x) for x in re.findall(rb"^\s*(\d+)\s*$", txt, re.M)[1:newp + 1]]
    return [(idx[i] if i < len(idx) else i + 1, z[i * ndim3:(i + 1) * ndim3])
            for i in range(newp)]


def read_user_modes(path):
    """in_mode file with modespec='user': lines 'n mlow mhigh' -> slot list [(m, n)]."""
    tok = open(path).read().split()
    nline = int(tok[1])
    rows = np.array(tok[5:5 + 3 * nline], dtype=int).reshape(nline, 3)
    return [(m, n) for n, lo, hi in rows for m in range(lo, hi + 1)]


def _shapes(s, sl, sr, cubic):
    """basis values at s in element [sl, sr]: (right h0, left h0, right h1, left h1)."""
    ds = sr - sl
    ssl, ssu = s - sl, s - sr
    if cubic:
        q1, q2 = ssl / ds, -ssu / ds
        return ((3 * q1 - 2 * q1 * q1) * q1, (3 * q2 - 2 * q2 * q2) * q2,
                ssu * q1 * q1, ssl * q2 * q2)
    sm = 0.5 * (sl + sr)
    return (-4 * ssl * ssu / ds ** 2, 0.0 * s,
            2 * (s - sm) * ssl / ds ** 2, 2 * (s - sm) * ssu / ds ** 2)


def read_pc_metadata_modes(path):
    """per-node slot lists [(m, n)] (k = 1..mnanzh) from a pc_metadata.dat dump."""
    rows, sec = [], None
    for line in open(path):
        t = line.split("#")[0].split()
        if line.startswith("[modes]"):
            sec = "modes"; continue
        if line.startswith("["):
            sec = None; continue
        if sec == "modes" and len(t) == 4:
            rows.append(tuple(int(x) for x in t))
    ng = max(r[0] for r in rows)
    per = [[] for _ in range(ng)]
    for j, k, m, n in sorted(rows):
        per[j - 1].append((m, n))
    return per


def reconstruct(x, nodes, gauss, slots, nglp=8, icompl=2, hcubic=0, modus="full"):
    """Return the same dict as readers.read_eigfun: s grid, m, n, present, fields.

    slots: list of (m, n) (same set at every node, modespec='user') or a list
    per node of such lists (cos family, k = 1..mnanzh(j))."""
    ng = len(nodes)
    per = slots if isinstance(slots[0], list) else [slots] * ng
    # global harmonic keys: A as (m, n), B (icompl=2) as (-m, -n)
    keys_node = []
    for sl in per:
        ks = list(sl) + ([(-m, -n) for m, n in sl] if icompl == 2 else [])
        keys_node.append(ks)
    uniq = sorted({k for ks in keys_node for k in ks}, key=lambda t: (t[1], t[0]))
    pos = {k: i for i, k in enumerate(uniq)}
    # node blocks: [var, slot, h]
    blocks, off = [], 0
    for ks in keys_node:
        nb = 2 * nglp * len(ks)
        blocks.append(x[off:off + nb].reshape(nglp, len(ks), 2))
        off += nb
    # evaluation grid: Gauss points 1 and 3 of every element plus both ends
    # (the sss grid of eigfuncp, a subset of the COTRANS Gauss grid)
    S = np.concatenate([[nodes[0]], gauss[1:-1].reshape(ng - 1, 4)[:, [0, 2]].ravel(),
                        [nodes[-1]]])
    el = np.clip(np.searchsorted(nodes, S, side="right") - 1, 0, ng - 2)
    names = VARS_FULL if modus == "full" else VARS_SUBS
    i1 = 1 if modus == "full" else 2                      # eigfuncp: quadratic slot
    H = len(uniq)
    fields = {names[v]: np.zeros((H, len(S)), complex) for v in range(nglp)}
    present = np.zeros((H, len(S)), bool)
    fac = {k: (0.5 / icompl if (icompl == 2 and k == (0, 0)) else 1.0) for k in uniq}
    for e in range(ng - 1):
        cols = np.flatnonzero(el == e)
        if not len(cols):
            continue
        for side, j in (("L", e), ("R", e + 1)):
            idx = np.array([pos[k] for k in keys_node[j]])
            f = np.array([fac[k] for k in keys_node[j]])
            present[np.ix_(idx, cols)] = True
            for v in range(nglp):
                iei = v + 1
                cubic = hcubic == 1 or not (iei == i1 or 3 <= iei <= nglp - 2)
                b = _shapes(S[cols], nodes[e], nodes[e + 1], cubic)
                bh0, bh1 = (b[1], b[3]) if side == "L" else (b[0], b[2])
                c = blocks[j][v]                          # (slots, 2)
                val = c[:, 0:1] * bh0[None, :] + c[:, 1:2] * bh1[None, :]
                np.add.at(fields[names[v]], (idx[:, None], cols[None, :]), f[:, None] * val)
    return dict(s=S, m=np.array([k[0] for k in uniq]), n=np.array([k[1] for k in uniq]),
                present=present, fields=fields, vars=list(fields))
