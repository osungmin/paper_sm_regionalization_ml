# Machine Learning for Soil Moisture Regionalization

This repository contains the modeling and visualization codes for the manuscript:

**Evaluating the Potential and Limitations of Machine Learning for Soil Moisture Regionalization in Data-Sparse Regions**

## Overview

This study investigates the spatial transferability of random forest (RF) models for soil moisture estimation across 35 grid cells in Asia, focusing on:

- The relationship between donor–target geographic distance and regionalization performance.
- The effect of the number of donor sites.
- The relationships between donor–target dissimilarities and regionalization performance.
- The effectiveness of alternative donor selection strategies.

## Repository Structure

| Script | Description |
|---|---|
| `donor_distance.py` | Data preparation, RF modeling, distance-based regionalization, and donor-count experiments. |
| `donor_index.py` | Donor composition experiments and evaluation of donor selection strategies. |
| `make_fig1_final.py` | Spatial distribution of study grids and nearest-neighbor distances. |
| `make_fig2_final.py` | Relationships between geographic distance and regionalization performance. |
| `make_fig3_final.py` | Effects of the number of donors on regionalization performance. |
| `make_fig4_final.py` | Relationships between donor–target dissimilarities and regionalization performance. |
| `make_fig5_final.py` | Comparison of donor selection strategies. |

## Requirements

- Python 3
- NumPy
- pandas
- SciPy
- scikit-learn
- Matplotlib
- Cartopy

Install the required packages:

```bash
pip install numpy pandas scipy scikit-learn matplotlib cartopy
```

## Data

The study uses in situ-derived soil moisture data from the International Soil Moisture Network (ISMN) and meteorological data from ERA5 for the period 2001–2024.

The input data directory must be specified using the `--root` argument.

## Running the Experiments

From the `modeling` directory, run:

```bash
python donor_distance.py --root /path/to/data --jobs 4
python donor_index.py --root /path/to/data --jobs 4
```

To perform additional sensitivity experiments:

```bash
python donor_distance.py --root /path/to/data --sensitivity --jobs 4
python donor_index.py --root /path/to/data --sensitivity --jobs 4
```

Modeling results are saved in `modeling/results_final/`.

## Generating Figures

After completing the modeling experiments, run the following scripts from the figure-script directory:

```bash
python make_fig1_final.py
python make_fig2_final.py
python make_fig3_final.py
python make_fig4_final.py
python make_fig5_final.py
```

The figures are saved in `modeling/results_final/figures/`.

## Citation

Citation information will be updated upon publication of the manuscript.

---
*Note: This README file is drafted and formatted with the assistance of ChatGPT.*
