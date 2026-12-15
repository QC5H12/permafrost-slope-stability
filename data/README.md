# Input data

Every input is public. `python -m pss.fetch` downloads all of it into `data/raw/`
(about 3 GB), and `python -m pss.pipeline` builds the 60 m model grids in `data/interim/`.
Neither folder is committed; only the small result tables in `results/` are.

| Input | Dataset | Source | How it is used |
|---|---|---|---|
| `dem/` | USGS 3DEP 2 arc-second DEM tiles | <https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/2/TIFF/current/> | Mosaicked and resampled to a 60 m Alaska Albers grid; slope and D8 upslope area |
| `ssurgo_polys.gpkg`, `ssurgo_props.csv`, `ssurgo_parent_material.csv` | SSURGO | USDA NRCS Soil Data Access, <https://sdmdataaccess.sc.egov.usda.gov/> | Bulk density, water content at 1/3 bar and Ksat (texture-class estimate where missing, Rawls et al., 1982); parent material crosswalked to Jorgenson et al. (2008) deposit types |
| `alt/alt_YYYY.nc` | ESA Permafrost_cci active layer thickness v5.0, 2010–2019 (Westermann et al., 2025) | <https://dap.ceda.ac.uk/neodc/esacci/permafrost/> | Decadal mean used as failure depth *z* |
| `climate/` | SNAP 771 m CMIP5 five-model average, decadal mean annual temperature (RCP4.5, 6.0, 8.5) and precipitation | <https://data.snap.uaf.edu/> | MAAT drives permafrost probability; 25% of 2010s precipitation is used as recharge *q* |
| `sim3340_gdb/` | Geologic Map of Alaska (Wilson et al., 2015), <https://doi.org/10.3133/SIM3340> | USGS | Glacier and open-water mask |
| `landslides/` | Alaska landslide inventory (Nicolazzo & Larsen, 2025), <https://doi.org/10.14509/31697> | Alaska DGGS | Slides, thaw slumps and flows, excluding bedrock and deep-seated failures, for validation |

The original study used USGS National Hydrologic Model recharge (Foks et al., 2025). Those
files need a ScienceBase sign-in, so the automated run uses the precipitation fraction instead.
