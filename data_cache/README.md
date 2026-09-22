# Data cache

Public datasets are downloaded into this folder by `python scripts/fetch_public_data.py` and are
verified by SHA-256 before use. Nothing here is redistributed with the package.

| Dataset | Used for | Source |
|---|---|---|
| CT slice location (UCI 206) | CT slice closed loops, real-data table | https://archive.ics.uci.edu/dataset/206/relative+location+of+ct+slices+on+axial+axis |
| Superconductivity (UCI 464) | superconductivity closed loops, real-data table | https://archive.ics.uci.edu/dataset/464/superconductivty+data |
| Corn NIR spectra, m5 instrument (Eigenvector Research) | corn closed loops, real-data table, threshold table | https://eigenvector.com/resources/data-sets/ |
| Riboflavin, rat eye, gasoline, Tecator | independent data screen only | see `src/hessian_ft_debiasing/benchmark_v2/independent_data_screen.py` |

Expected layout after fetching: `ct_slices/archive.zip`, `superconductivity/archive.zip`, and
`independent_data_screen_20260920/corn.mat.zip` (plus the four other screen files).
