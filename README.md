# castor3d.viz — 3D viewer for a CASTOR3D run

Builds one self-contained HTML page showing the grid, the equilibrium and the
eigenfunctions of a CASTOR3D run. The data is embedded in the page, so it
opens offline in any browser. Needs only numpy.

![W7-X n01-16_m6_nowall, Equilibrium tab: |B| on the s = 1 surface with field lines, and the rotational-transform profile below](docs/w7x_equilibrium.png)

*W7-X `n01-16_m6_nowall` (nfp 5, 97 radial nodes), Equilibrium tab: |B| on the
boundary surface with field lines, and ι(s) below with the q = 1 surface dashed.*

## Usage

```bash
cd castor3d/python
python3 -m castor3d.viz --case ../../case000_kink_elli3d --out-num elli_n1_num05_rtor2
```

This writes `<out_num>_viewer.html` (about 8 MB for num05 with two eigenfunctions).

`--case` can be either:
- a case directory with `input/`, `out_cotrans/`, `out_castor3d/`, or
- a flat run directory holding `in_<out_num>.dat` and the outputs side by side.

## Inputs (found automatically)

| What        | Where it comes from                                                   |
|-------------|-----------------------------------------------------------------------|
| deck        | `in_<out_num>.dat` in the case dir or `input/`                        |
| equilibrium | COTRANS Modus-6 file named by the deck's `inequilib` (no `_N` suffix) |
| solution    | `rre*`/`rim*` files if present, else raw `eigfun_<out_num>`           |

The raw `eigfun_` path also needs the mode file (`modespec='user'`) or
`pc_metadata.dat` (`modespec='iota'`), plus `cas_out_<out_num>`.

## Options

| Option          | Meaning                                                    |
|-----------------|------------------------------------------------------------|
| `--deck`        | input deck (default `in_<out_num>.dat`)                    |
| `--cotrans`     | COTRANS Modus-6 equilibrium file                           |
| `--castor`      | directory with the eigval / eigfun / rre files             |
| `--modes`       | mode file or `pc_metadata.dat`                             |
| `--raw`         | use `eigfun_<out_num>` even if rre files exist             |
| `--eig I ...`   | eigenfunction indices to include (default: all)            |
| `--title`       | title shown in the viewer                                  |
| `--page-title`  | browser-tab name (default "CASTOR3D Viewer")               |
| `-o, --output`  | output HTML path                                           |
| `--json`        | also write the bare data bundle                            |
| `--fragment`    | omit the html/head/body skeleton (for embedding)           |

## Files

- `__main__.py` — command line and input discovery
- `readers.py` — COTRANS Modus-6 and rre/rim readers
- `eigvec.py` — eigenfunction reconstruction from raw `eigfun_` (port of `diag/eigfuncp.f90`)
- `equilibrium.py` — equilibrium quantities on the grid
- `bundle.py` — packs the data and writes the page
- `viewer.html` — page template

More detail (file formats, conventions checked, W7-X run): `memory/usage/viewer.md`.
