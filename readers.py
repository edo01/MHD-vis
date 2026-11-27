"""Readers for the files the 3D viewer needs.

  read_cotrans0   COTRANS Modus-6 equilibrium file (`in_castor_t_<sfl>_<out_num>`,
                  no suffix), written by src/cotrans/m6/write0_m6.f90
  read_meshlist   radial node list (`meshlist_*.dat`)
  read_eigval     CASTOR3D `eigval_<out_num>`
  read_eigfun     CASTOR3D xmgrace eigenfunction files `rre<var><idx>_<out_num>`
                  and `rim<var><idx>_<out_num>` (src/castor3d/diag/eigfuncp.f90)

Conventions (checked against the Fortran):
  * angles u, v in [0, 1); a harmonic is exp(2 pi i (m u + n v))
    (diag/mod_update_pert_local.f90:97)
  * equilibrium Fourier tables are indexed (m = 0..mpol, nn = -ntor..ntor) with
    true toroidal number n = nn * nfp (main/read_metric0.f90, strided reads)
  * the stored phi-shift table already carries the 2 pi (write0_m6.f90:114),
    so phi_cyl = 2 pi v + sum V_mn
"""
import glob
import os
import re
import struct

import numpy as np

PROFILES = ("iota dsiota pres dspres dsspres jpol dsjpol itor dsitor "
            "ftor dsftor dssftor fpol dsfpol dssfpol").split()
TABLES = ("R Z V dsR dsZ dsV dssR dssZ dssV Bu Bv dsBu dsBv").split()


def _records(path):
    """Fortran sequential unformatted, 4-byte markers, little endian."""
    with open(path, "rb") as f:
        while True:
            h = f.read(4)
            if not h:
                return
            n = struct.unpack("<i", h)[0]
            buf = f.read(n)
            if struct.unpack("<i", f.read(4))[0] != n:
                raise IOError(f"{path}: bad record marker")
            yield buf


def read_cotrans0(path):
    """Return dict with grids, profiles, and cos/sin tables of shape
    (nse+1, 2*ntor+1, mpol+1) indexed [k, nn+ntor, m]."""
    recs = _records(path)
    hdr = np.frombuffer(next(recs), "<f8")
    flags = np.frombuffer(next(recs), "<f8")
    avers, aflux, aflow, ampol, antor, anse, ans, anfp = hdr
    nfp = int(anfp)
    mpol = int(ampol) - 1
    ntor = int(antor) // nfp
    nse = int(anse)
    out = dict(version=int(avers), sfl=int(aflux), nfp=nfp, mpol=mpol, ntor=ntor,
               ftrap=bool(flags[0]))
    out["sse"] = np.frombuffer(next(recs), "<f8").copy()
    out["ss"] = np.frombuffer(next(recs), "<f8").copy()
    for p in PROFILES:
        out[p] = np.frombuffer(next(recs), "<f8").copy()
    shape = (nse + 1, 2 * ntor + 1, mpol + 1)
    order = TABLES[:6] + (["ftrap", "r02d", "r03d", "aspi2d", "aspi3d"]
                          if out["ftrap"] else []) + TABLES[6:]
    for name in order:
        if name in TABLES:
            for cs in "cs":
                out[name + cs] = np.frombuffer(next(recs), "<f8").reshape(shape).copy()
        else:
            out[name] = np.frombuffer(next(recs), "<f8").copy()
    out["m"] = np.arange(mpol + 1)
    out["n"] = np.arange(-ntor, ntor + 1) * nfp
    return out


def read_meshlist(path):
    with open(path) as f:
        tok = f.read().split()
    # gtype / 'user' / ng / s_1 ... s_ng
    ng = int(tok[2])
    return np.array([float(t) for t in tok[3:3 + ng]])


def read_eigval(path):
    """'interesting' eigenvalues: list of (growth [1/s], freq [1/s], flag, idx)."""
    rows = []
    with open(path) as f:
        f.readline()
        for line in f:
            if line.startswith("&&"):
                break
            t = line.split()
            rows.append((float(t[0]), float(t[1]), int(t[2]), int(t[3])))
    return rows


VARS_FULL = ["rho", "v1", "v2", "v3", "t", "a1", "a2", "a3"]
VARS_SUBS = ["v1", "v2", "v3", "p", "a1", "a2", "a3"]


def _read_xmgr(path):
    """-> list of (m, n, s array, value array)."""
    curves, m = [], None
    with open(path) as f:
        for line in f:
            if "eigenfunction m,n:" in line:
                t = line.split(":")[-1].split()
                m, n = int(t[0]), int(t[1])
                s, y = [], []
            elif line.startswith("&&"):
                curves.append((m, n, np.array(s), np.array(y)))
            elif line.startswith("#") or not line.strip():
                continue
            else:
                a, b = line.split()
                s.append(float(a)); y.append(float(b))
    return curves


def read_eigfun(directory, out_num, idx=1):
    """Complex harmonic profiles X_mn(s) for every variable present.

    Returns dict(s=grid, m=int array, n=int array, present=bool (H, S),
    fields={var: complex (H, S)}).  A harmonic missing at some s (the 'iota'
    mode window moves with radius) is zero there and present=False."""
    tag = f"{idx:03d}_{out_num}"
    fields, s_grid, keys, present = {}, None, None, None
    names = VARS_FULL if os.path.exists(os.path.join(directory, f"rrerho{tag}")) \
        else VARS_SUBS
    for v in names:
        fr = os.path.join(directory, f"rre{v}{tag}")
        fi = os.path.join(directory, f"rim{v}{tag}")
        if not os.path.exists(fr):
            continue
        cr, ci = _read_xmgr(fr), _read_xmgr(fi)
        if s_grid is None:
            s_grid = max((c[2] for c in cr), key=len)
            keys = [(c[0], c[1]) for c in cr]
            present = np.zeros((len(keys), len(s_grid)), bool)
        X = np.zeros((len(keys), len(s_grid)), complex)
        for h, ((m, n, s, yr), (_, _, _, yi)) in enumerate(zip(cr, ci)):
            if len(s) <= 1:
                continue
            j = np.searchsorted(s_grid, s)
            X[h, j] = yr + 1j * yi
            present[h, j] = True
        fields[v] = X
    if s_grid is None:
        raise FileNotFoundError(f"no eigenfunction files rre*{tag} in {directory}")
    keep = present.any(1)
    return dict(s=s_grid, m=np.array([k[0] for k in keys])[keep],
                n=np.array([k[1] for k in keys])[keep], present=present[keep],
                fields={v: X[keep] for v, X in fields.items()}, vars=list(fields))


def eigfun_indices(directory, out_num):
    out = []
    for p in glob.glob(os.path.join(directory, f"rre*_{out_num}")):
        mo = re.match(r"rre[a-z0-9]*?(\d{3})_" + re.escape(out_num) + "$",
                      os.path.basename(p))
        if mo:
            out.append(int(mo.group(1)))
    return sorted(set(out))
