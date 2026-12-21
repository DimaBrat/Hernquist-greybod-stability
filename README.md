# Greybody factors of a black hole in a Hernquist dark-matter halo (HPM)

Code that reproduces all tables, figures and numbers in the paper
"Greybody factors of a black hole in a Hernquist dark-matter halo from a
homotopy expansion around the Pöschl–Teller barrier".

Model: the Cardoso et al. (2022) black hole in a Hernquist halo, with
M_BH = 1, M = 10 and M/a0 = 0, 0.01, 0.05, 0.1.

## Files

| File | What it is |
|---|---|
| `hernquist_greybody.ipynb` | Main notebook. Run all cells top to bottom. |
| `hernquist_greybody_executed.ipynb` | Same notebook with all outputs saved. |
| `hern_core.py` | Core module (potentials, Numerov, HPM, Padé, WKB-1/3/6, Boonserm–Visser). The notebook rewrites it from its own cell. |
| `hern_results.pkl` | Cached production run. Delete it to recompute everything (about 3 minutes on 4 cores). |
| `hern_results.npz` | Main arrays (frequency grid, numerical and HPM grey-body factors, PT parameters). |
| `figs/` | Figures 1–5 as PDF and PNG. |

## Run

```bash
pip install -r requirements.txt
jupyter notebook hernquist_greybody.ipynb
```

The notebook prints Tables I–III in LaTeX form and every number quoted in the
text (λ bounds, scaling checks, absorption cross section, low-frequency limit,
emission peaks, evaporation time, Boonserm–Visser bound, HPM/WKB accuracy),
so they can be compared with the paper one to one.

Tested with Python 3, numpy 2.5, scipy 1.18, matplotlib 3.11, mpmath 1.4.
