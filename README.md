# DEA meets Machine Learning
## Orthogonalized DEA for Focal Input Efficiency
- [preprint](https://papers.ssrn.com/abstract=5216241)

## Tree-Based DEA for Focal Input Efficiency
- [preprint](https://papers.ssrn.com/abstract=5216670)

# 🛠️ WIP: Refactoring in Progress

## Reproducibility (Tree-Based DEA)

All figures, tables, and reported numbers in the *Tree-Based DEA* manuscript can
be regenerated from this repository. All paths are relative to the repository
root; no absolute paths or network access are required.

**Environment.** Python 3.9+; exact tested versions are pinned in
`requirements.txt` (`pip install -r requirements.txt`). Results were verified to
be identical with recent releases (numpy 2.4, pandas 3.1, scipy 1.17,
scikit-learn 1.9). `lightgbm` and `mapie` are only needed for the separate
Orthogonalized-DEA notebook.

**Contents.**
| File | Purpose |
|---|---|
| `model/dae.py` | CCR (constant-returns) DEA solver. Each unit's ratio program is solved **exactly** as a linear program (Charnes–Cooper multiplier form, SciPy `linprog` / HiGHS). Scores are guaranteed to lie in `(0, 1]`; a failed LP raises an error instead of returning an invalid score. |
| `notebooks/tree_based_DEA.ipynb` | Simulation study (Table 1, Fig. 2), within-leaf correlation analysis (Fig. 3), and the Japanese-firm DEA illustration (Fig. 5). Run from the `notebooks/` folder. Table 1's `Leaf 1, …, Leaf 11` correspond to `leaf_id` in ascending order (column `paper_label`). |
| `notebooks/revision_analysis.py` | Table 1 (leaf-wise slopes), Monte Carlo **bias/MSE** (Table 2), **stability** analyses (Fig. 4 and the efficiency-stability numbers in Sec. 5.4) and the **hyperparameter** sweep (Table 3). |
| `notebooks/make_figures.py` | Regenerates every manuscript figure as vector PDF into `figures/` (created automatically). |
| `data/gbizinfo_df_japan2023.csv` | Firm-level dataset (METI gBizINFO, FY2023). |

**Commands** (can be run from any directory):
```bash
pip install -r requirements.txt

# Tables 1-3 and the stability numbers (prints tables; writes CSVs to notebooks/)
python notebooks/revision_analysis.py
#   -> out_table1_leaf_slopes.csv, out_bias_mse.csv, out_stability_realdata.csv,
#      out_stability_sim.csv, out_hyperparam_sweep.csv

# All manuscript figures as vector PDF
python notebooks/make_figures.py
#   -> figures/sim_regplot.pdf, correlation-hist.pdf, stability-hist.pdf,
#      multi-leaf.pdf, single-leaf.pdf

# Notebook (executes top to bottom without manual changes)
cd notebooks && jupyter nbconvert --to notebook --execute tree_based_DEA.ipynb
```

Runtime: a few minutes on a laptop (the bias/MSE study with 200 replications dominates).
