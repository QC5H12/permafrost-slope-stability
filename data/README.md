# Input data

The DEM is streamed automatically from the USGS 3DEP cloud bucket and SSURGO soils are
queried live from Soil Data Access. Everything else goes in `data/raw/` with the names
set in `config.yaml`. All of it is public.

| File (`data/raw/`) | Dataset | Source | Notes |
|---|---|---|---|
| *(streamed)* | USGS 3DEP 1/3 arc-second DEM (IFSAR-derived in Alaska) | <https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current/> | The dissertation used the 5 m IFSAR DTM (Carswell, 2013); point `inputs.dem` at a local 5 m mosaic to match it |
| *(queried)* | SSURGO soil properties | USDA NRCS Soil Data Access, <https://sdmdataaccess.sc.egov.usda.gov/> | Bulk density, water content at 1/3 bar, Ksat; Ksat estimated from texture (Rawls et al., 1982) where missing |
| `permafrost_cci_alt.tif` | ESA Permafrost_cci active layer thickness v5.0 (Westermann et al., 2025) | NERC EDS CEDA archive | Used as failure depth *z* (m) |
| `nhm_recharge.gpkg` | NHM-PRMS Alaska monthly HUC12 aggregations, 1980–2021 (Foks et al., 2025) | USGS ScienceBase | Aggregate to annual recharge `q` in m/yr per HUC12 polygon |
| `geology_jorgenson.gpkg` | Geologic Map of Alaska (Wilson et al., 2015), <https://doi.org/10.3133/SIM3340> | USGS | Needs a `deposit` column using the Jorgenson et al. (2008) deposit names in `pss/permafrost.py` |
| `maat/{scenario}_{decade}.tif` | Decadal mean annual air temperature, RCP4.5 / 6.0 / 8.5 | RCP climate projections (source to be confirmed) | e.g. `rcp85_2040_2049.tif`, °C |
| `alaska_landslides.gpkg` | Alaska landslide inventory (Nicolazzo & Larsen, 2025), <https://doi.org/10.14509/31697> | Alaska DGGS | Filtered to shallow failure types (shallow slides, RTS, ALD) |
