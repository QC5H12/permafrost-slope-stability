# Permafrost-controlled slope stability in the Alaska Range

A reproducible Python rebuild of my BSc Geography dissertation (University of Southampton, 2026):
*Modelling climate-driven changes in permafrost-controlled slope stability using a
thermo-hydro-mechanical framework.*

**Walkthrough:** <https://qc5h12.github.io/projects/permafrost-slope-stability/>

The model couples an infinite-slope limit-equilibrium model (critical friction angle
for a thawed, partly saturated slope) with a permafrost probability model driven by
mean annual air temperature and surficial geology (Jorgenson et al., 2008), giving a
thaw-weighted instability index `I = (1 - P_f) * phi_crit`. That index is then run
through RCP4.5, 6.0 and 8.5 decadal climate projections to 2049 and validated against the
Alaska landslide inventory.

## Layout

```
src/pss/
  fetch.py        downloads every public input into data/raw/
  terrain.py      Horn slope, priority-flood fill, D8 upslope area (numba)
  soils.py        SSURGO via Soil Data Access; depth/component weighting; texture Ksat fallback
  deposits.py     SSURGO parent material -> Jorgenson deposit types, with a terrain fallback
  model.py        saturated depth, critical friction angle, FS, instability index, classes
  permafrost.py   Jorgenson et al. (2008) MAAT thresholds by deposit type
  validation.py   presence/absence sampling, logistic regression ROC/AUC
  pipeline.py     runs every stage from config.yaml
tests/            unit tests for each equation
index.qmd         Quarto source for the walkthrough page (rendered into docs/)
data/README.md    where each input dataset comes from
```

## Run it

```bash
conda env create -f environment.yml && conda activate pss
pytest
python -m pss.fetch             # downloads every input (about 3 GB) into data/raw/
python -m pss.pipeline          # builds 60 m grids in data/interim/ and tables in results/
quarto render                   # rebuilds docs/
```

The walkthrough is published on my portfolio site: copy the contents of `docs/` into
`projects/permafrost-slope-stability/` in the `qc5h12.github.io` repository.

## Hydrological formulation

`model.form` in `config.yaml` selects the saturated-depth formulation: `standard`
(Montgomery & Dietrich, 1994, saturation capped at the ground surface) or `original`
(the formulation used in the 2026 study, for reproducing its published figures).
