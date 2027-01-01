# Detection limits for the ice-sheet signal in length of day

Code, data and results for the manuscript of the same title.

Author: Md. Muttakin Ali, University of Information Technology and Sciences, Dhaka, Bangladesh.

## Folders
| Folder | Contents |
|---|---|
| `data/` | `dataset.csv` (monthly series) and a check of its LOD values against IERS EOP 20 C04 |
| `model_search/` | Fits of 17 noise models at four spike limits |
| `bootstrap/` | Uncertainty of the detection limits (`first_run/`, `new_fits/`) |
| `surrogate_test/` | Surrogate test of the AR(15) gain over GGM |
| `ar1_experiment/` | False detections with AR(1) error models (Kaggle notebook) |
| `results/` | Saved outputs |
| `figures_and_checks/` | Draws the three figures (`figs.py`); exploratory start-year and AR(15) checks (`checks.py`), hydrology check (`hydrology_check.py`), conditions for detection (`detection_conditions.py`) |

## Running
Python 3 with the packages in `requirements.txt`. The long runs were made on Kaggle CPU notebooks.

- Check LOD values: `cd data/c04_check && python verify_c04.py`
- Check the newer mascon release: `cd data/mascon_check && python verify_mascon.py greenland_mass_200204_202609.txt antarctica_mass_200204_202609.txt`
- Model search: `cd model_search && python search.py dataset.csv HOURS pi,half,two,four`
- Merge the four Kaggle result zips: `python merge.py zip1 zip2 zip3 zip4`
- Surrogate test: `surr2.py` takes START_YEAR NSIM LADDERS HOURS; set `LOD_DATA` to the dataset path.
- Bootstrap (new fits): run both notebooks in `bootstrap/new_fits/` with `dataset.csv` as input.
- Merge with the 18 earlier fits: `cd bootstrap/new_fits && python merge_bootstrap.py progress_new0.csv progress_new1.csv`, then `python summary_33.py`.
  The merged table is also in `results/bootstrap_33_fits.csv`.
- Figures and smaller checks: `cd figures_and_checks`, then run any of
  `figs.py` (Figures 1-3), `ice_prediction.py` (Section 2.1), `checks.py` (Section 4.2, Table 2, Figure 3 numbers),
  `peak_search.py` and `hydrology_check.py` (Section 4.5), `detection_conditions.py` (Section 5.1, Table S2),
  `assumption_checks.py` (Section 4.7, Table 5; two to three minutes).
  Saved output is in the matching `*_output.txt`. `hydrology_check.py` takes a few minutes.
  `peak_search.py` was rewritten for this folder, because the original script was not kept; the result is the same:
  no significant line.

The versions in `requirements.txt` are those used to re-test this folder. `dataset.csv` was compiled for the preprint;
the script that compiled it from the providers' files is not included.

The rules files (`*_RULES.md`) record what was fixed before each run and what had already been seen.
They are not pre-registrations.

## Licence
The code is under the MIT licence (`LICENSE`). It does not cover the data, which belong to the providers below.

## Data sources
Please cite the original providers if you use the data.

- Length of day: IERS EOP 20 C04, Earth Orientation Centre, Paris Observatory. `data/c04_check/eopc04.1962-now` is an unaltered copy.
- Atmospheric, oceanic and hydrological angular momentum: ESMGFZ, GFZ Potsdam (Dobslaw and Dill 2018, https://doi.org/10.1016/j.asr.2017.11.044). `dataset.csv` holds monthly values derived from these products.
- Greenland and Antarctic mass: JPL GRACE and GRACE-FO mascons, PO.DAAC (RL06.1Mv03 in `dataset.csv`, https://doi.org/10.5067/TEMSC-3JC63; RL06.3Mv04 in `data/mascon_check/`, https://doi.org/10.5067/TEMSC-3JC634).
- CO2: NOAA Global Monitoring Laboratory. Temperature: NASA GISS GISTEMP. Neither is used in this paper.

## Archive
https://doi.org/10.5281/zenodo.25863495 (always points to the latest version).

## Earlier version
Preprint: https://doi.org/10.21203/rs.3.rs-11738080/v1
