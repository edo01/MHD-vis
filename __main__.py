"""Build a self-contained 3D viewer (HTML) for one CASTOR3D run.

  cd castor3d/python
  python3 -m castor3d.viz --case ../../case000_kink_elli3d --out-num elli_n1_num05_rtor2
  python3 -m castor3d.viz --case /tokp/work/.../test --out-num n01-16_m6_nowall   # flat run dir

The case may be a directory with input/, out_cotrans/, out_castor3d/ (and
compare/), or a flat run directory holding the deck in_<out_num>.dat and the
outputs side by side.  Found automatically (override with the options):
  deck          in_<out_num>.dat in the case dir or input/
  equilibrium   the deck's `inequilib`, resolved against the run directory
  solution      rre*/rim* files if CASTOR3D wrote them, else the raw
                eigenvector eigfun_<out_num> (needs the deck, the mode file or
                pc_metadata.dat, and cas_out_<out_num> for hcubic/nglp)
Writes <out_num>_viewer.html with the data embedded.
"""
import argparse
import glob
import os
import re
import sys

from .bundle import build, write

HERE = os.path.dirname(os.path.abspath(__file__))


def nml(txt, key):
    mo = re.search(r"(?<![\w!])" + key + r"\s*=\s*'?([^',\s!]+)", txt, re.I)
    return mo.group(1) if mo else None


def find_deck(case, out_num):
    for p in (os.path.join(case, f"in_{out_num}.dat"),
              os.path.join(case, "input", f"in_{out_num}.dat")):
        if os.path.exists(p):
            return p
    return None


def find_castor(case, out_num):
    for d in ("", "out_castor3d", "compare"):
        p = os.path.join(case, d)
        if glob.glob(os.path.join(p, f"rre*_{out_num}")) or \
                os.path.exists(os.path.join(p, f"eigfun_{out_num}")) or \
                os.path.exists(os.path.join(p, f"eigval_{out_num}")):
            return os.path.normpath(p)
    sys.exit("cannot find eigval/eigfun/rre files; pass --castor")


def find_cotrans(case, deck, rundir):
    if deck:
        inequ = nml(open(deck).read(), "inequilib")
        if inequ:
            for base in (rundir, os.path.join(case, "out_castor3d"), case):
                p = os.path.normpath(os.path.join(base, inequ))
                if os.path.exists(p):
                    return p
    cands = [p for p in glob.glob(os.path.join(case, "out_cotrans", "in_castor_t_*"))
             if not re.search(r"_\d+$", p)]
    if len(cands) == 1:
        return cands[0]
    sys.exit(f"cannot find the COTRANS equilibrium file; pass --cotrans ({cands})")


def raw_settings(deck, rundir, out_num, modes_arg):
    from .eigvec import read_user_modes, read_pc_metadata_modes
    txt = open(deck).read()
    icompl = int(nml(txt, "icompl") or 1)
    modus = (nml(txt, "modus") or "full").lower()
    cas = os.path.join(rundir, f"cas_out_{out_num}")
    hcubic, nglp = 0, 8 if modus == "full" else 7
    if os.path.exists(cas):
        co = open(cas, errors="replace").read()
        mo = re.search(r"hcubic\s*=\s*(\d)", co)
        hcubic = int(mo.group(1)) if mo else 0
        mo = re.search(r"nglp\s*=\s*(\d+)", co)
        nglp = int(mo.group(1)) if mo else nglp
    else:
        print(f"warning: no {cas}; assuming hcubic=0, nglp={nglp}")
    if modes_arg and modes_arg.endswith("pc_metadata.dat"):
        slots = read_pc_metadata_modes(modes_arg)
    else:
        spec = (nml(txt, "modespec") or "user").lower()
        mfile = modes_arg or os.path.join(os.path.dirname(deck), nml(txt, "modedat"))
        if spec != "user" and not modes_arg:
            meta = os.path.join(rundir, "pc_metadata.dat")
            if not os.path.exists(meta):
                sys.exit("modespec='iota': pass --modes <pc_metadata.dat> of this run")
            slots = read_pc_metadata_modes(meta)
        else:
            slots = read_user_modes(mfile)
    print(f"raw eigvec   icompl={icompl} modus={modus} hcubic={hcubic} nglp={nglp}")
    return dict(slots=slots, nglp=nglp, icompl=icompl, hcubic=hcubic, modus=modus)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", required=True, help="case or run directory")
    ap.add_argument("--out-num", required=True, help="CASTOR3D out_num of the run")
    ap.add_argument("--deck", help="CASTOR3D input deck (default in_<out_num>.dat)")
    ap.add_argument("--cotrans", help="COTRANS Modus-6 equilibrium file (no _N suffix)")
    ap.add_argument("--castor", help="directory with eigval/eigfun/rre files")
    ap.add_argument("--modes", help="mode file (modespec='user') or pc_metadata.dat")
    ap.add_argument("--raw", action="store_true", help="use eigfun_<out_num> even if rre files exist")
    ap.add_argument("--eig", type=int, nargs="*", help="eigenfunction indices (default: all)")
    ap.add_argument("--title", help="title shown in the viewer")
    ap.add_argument("--page-title", help="browser-tab / gallery name (default 'CASTOR3D Viewer')")
    ap.add_argument("-o", "--output", help="output HTML (default <out_num>_viewer.html)")
    ap.add_argument("--json", help="also write the bare bundle here")
    ap.add_argument("--fragment", action="store_true",
                    help="write the page without the <html>/<head>/<body> skeleton")
    a = ap.parse_args()

    deck = a.deck or find_deck(a.case, a.out_num)
    cas = a.castor or find_castor(a.case, a.out_num)
    cot = a.cotrans or find_cotrans(a.case, deck, os.path.dirname(deck) if deck else cas)
    has_rre = bool(glob.glob(os.path.join(cas, f"rre*_{a.out_num}")))
    raw = None
    if a.raw or (not has_rre and os.path.exists(os.path.join(cas, f"eigfun_{a.out_num}"))):
        if not deck:
            sys.exit("the raw eigenvector needs the deck; pass --deck")
        raw = raw_settings(deck, cas, a.out_num, a.modes)
    print(f"deck         {deck}\nequilibrium  {cot}\nsolution     {cas}"
          f" ({'eigfun, raw' if raw else 'rre/rim files'})")
    b = build(cot, cas, a.out_num, eig=a.eig, title=a.title, raw=raw)
    if a.json:
        print(f"bundle       {a.json}  {write(b, a.json) / 1e6:.1f} MB")
    import json
    tpl = open(os.path.join(HERE, "viewer.html")).read()
    page = tpl.replace("/*DATA*/", json.dumps(b, separators=(",", ":")), 1)
    if a.page_title:
        page = page.replace("<title>CASTOR3D Viewer</title>", f"<title>{a.page_title}</title>", 1)
    if a.fragment:     # for hosts that add their own <html>/<head>/<body>
        html = page
    else:
        html = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
                '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
                '</head>\n<body>\n' + page + '</body>\n</html>\n')
    out = a.output or f"{a.out_num}_viewer.html"
    with open(out, "w") as f:
        f.write(html)
    print(f"viewer       {out}  {os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
