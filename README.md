# Football Scouting Pipeline: Performance-to-Cost Player Analysis

## 🗺️ Overview

This repository provides an **open, adaptable pipeline** for identifying
players with a favorable performance-to-cost profile using unsupervised
machine learning (DBSCAN, Isolation Forest, LOF, One-Class SVM).

The **2024 Brazilian Championship is included only as a worked example**
of the full pipeline. The modeling code itself is league- and
season-agnostic: any dataset that follows the standard schema described
in `notebook_and_data/2_standard_schema/SCHEMA.md` can be used as input.

This repository accompanies the paper *"Artificial Intelligence in
Football Scouting: Systematic Literature Review and Application with
Unsupervised Machine Learning."

------------------------------------------------------------------------

## 🗂️ Repository structure

```text
football-scouting-pipeline/
│
├── dashboard/                              Streamlit app for interactive exploration
│   ├── .streamlit/
│   │   └── config.toml
│   ├── main.py
│   └── requirements.txt                    Python dependencies for the dashboard
│
├── notebook_and_data/
│   ├── requirements.txt                    Python dependencies for the notebooks in this directory
│   │
│   ├── 1_data_ingestion/                    Source-specific extraction and cleaning
│   │   ├── fbref_transfermarkt_to_standard_schema.ipynb
│   │   ├── input_data/
│   │   │   ├── fbref_stats.xlsx
│   │   │   └── transfermarkt_stats.xlsx
│   │   └── output_data/
│   │       ├── financial_data.xlsx
│   │       ├── performance_data.xlsx
│   │       └── players_dataset.xlsx
│   │
│   ├── 2_standard_schema/                   Data contract for the modeling pipeline
│   │   ├── SCHEMA.md
│   │   └── schema_template.xlsx
│   │
│   └── 3_modeling/                          League- and season-agnostic core pipeline
│       ├── clustering_scoring_pipeline.ipynb
│       └── results/
│           ├── alpha_sensitivity.xlsx
│           ├── dbscan_alpha_agreement.xlsx
│           ├── df_clusters.xlsx
│           ├── fw_clusters.xlsx
│           ├── gk_clusters.xlsx
│           ├── mf_clusters.xlsx
│           └── outlier_agreement.xlsx
│
└── supplementary_results/                  Additional results for the 2024 Brazilian Championship
    ├── Defenders/
    │   ├── best_dbscan_model_df.txt
    │   ├── Defenders (PCA).png
    │   ├── performance_df.png
    │   ├── scouting_purposes_df.txt
    │   ├── top_30_hybrid_scores_df.png
    │   └── top_outliers_IF_LOF_OCSVM_df.png
    │
    ├── Goalkeepers/
    │   ├── best_dbscan_model_gk.txt
    │   ├── Goalkeepers (PCA).png
    │   ├── performance_gk.png
    │   ├── scouting_purposes_gk.txt
    │   ├── top_15_hybrid_scores_gk.png
    │   └── top_outliers_IF_LOF_OCSVM_gk.png
    │
    └── Midfielders/
        ├── best_dbscan_model_mf.txt
        ├── Midfielders (PCA).png
        ├── performance_mf.png
        ├── scouting_purposes_mf.txt
        ├── top_30_hybrid_scores_mf.png
        └── top_outliers_IF_LOF_OCSVM_mf.png
```

- **`1_data_ingestion/`**: the included notebook is a *reference
  implementation* for FBRef (via ScraperFC) and Transfermarkt data for
  the 2024 Brazilian Championship. Raw scraping scripts are not
  included (see Data and Code Availability below); this notebook starts
  from already scraped `.xlsx` files.
- **`2_standard_schema/`**: the data contract expected by the modeling
  pipeline. To apply this pipeline to another league, season, or data
  source, map your own data to this schema and skip step 1 entirely.
- **`3_modeling/`**: the core modeling pipeline, whose analyses can be
  reproduced using the provided analysis-ready dataset or other datasets
  following the standard schema (clustering, feature engineering,
  performance/cost-benefit scoring, hybrid score, and IF/LOF/OCSVM
  baselines). Key parameters (minimum minutes, DBSCAN grid, α weight,
  k-nearest-neighbors, and baseline contamination rate) are centralized
  in a configuration block at the top of the notebook. The notebook also includes
  a sensitivity analysis of the DBSCAN model-selection parameter `alpha`,
  pairwise Jaccard comparisons between DBSCAN noise sets obtained under different `alpha`
  values, and comparisons between the outlier sets identified by DBSCAN, Isolation Forest,
  LOF, and OCSVM. The alternative methods use documented heuristic settings and serve as
  exploratory cross-checks rather than optimized benchmarks.
- **`dashboard/`**: Streamlit app for interactive exploration of the
  pre-processed dataset (`players_dataset.xlsx`), before the
  position-specific correlation-driven feature removal performed inside
  `3_modeling/`. This is intentional: it lets dashboard users inspect
  and filter raw attributes (e.g., Aerials Won/Lost, Successful/
  Unsuccessful Take-Ons) that the modeling notebook later consolidates
  into rates for specific positions.
- **`supplementary_results/`**: extended results for the 2024 Brazilian
  Championship example (all positions), referenced in the paper.

------------------------------------------------------------------------

## ⚽ Adapting to a new league, season, or data source

1. Collect player attributes matching the standard schema (see
   `notebook_and_data/2_standard_schema/SCHEMA.md` and
   `schema_template.xlsx` for column definitions, units, and
   per-position sheet requirements).
2. Save your file as `players_dataset.xlsx` (or any name you prefer)
   anywhere convenient — e.g., inside `3_modeling/` — following the
   same sheet structure (`FW`, `MF`, `DF`, `GK`).
3. Point the file-loading cells in
   `3_modeling/clustering_scoring_pipeline.ipynb` to your file's path,
   and adjust the configuration block at the top of the notebook as
   needed (minimum minutes played, DBSCAN search grid, α weight,
   k-nearest-neighbors, baseline contamination rate).
4. Run the notebook. Results are saved to `3_modeling/results/`.
5. (Optional) Run the Streamlit dashboard and upload your
   `players_dataset.xlsx` file through the sidebar to explore the
   data interactively.

------------------------------------------------------------------------

## 🔗 Access to the Dashboard

The interactive dashboard is available online at:

👉 https://scouting-brazilian-championship-2024.onrender.com

Access is restricted to authorized users. Login credentials are
configured through Render environment variables and are not included
in the public repository. Contact the repository maintainer to request
access. For local deployment, credentials can be configured through
`dashboard/.streamlit/secrets.toml` or environment variables.

------------------------------------------------------------------------

## 📦 Data and Code Availability

The preprocessed, analysis-ready dataset (`players_dataset.xlsx`), the
feature-engineering and preprocessing source code, the modeling
notebook, and the interactive Streamlit dashboard are available in this
repository.

Raw data collection scripts are **not included**: FBRef has since lost
access to Opta-sourced advanced statistics, so the original scraping
approach used to build our example dataset (2024 Brazilian
Championship) is no longer fully reproducible against FBRef's current
public content. The `1_data_ingestion/` notebook is provided as a
*reference implementation* documenting how the raw data was originally
collected and cleaned, not as a guaranteed reproducible scraper.

Users wishing to apply this pipeline to another league, season, or data
source do not need to reproduce this ingestion step. Instead, they can
collect an equivalent set of player attributes themselves, following
the standard schema defined in `2_standard_schema/SCHEMA.md` (and
`schema_template.xlsx`), and feed the resulting file directly into
`3_modeling/clustering_scoring_pipeline.ipynb`, which is fully
league- and season-agnostic.

------------------------------------------------------------------------

## 📝 Citation

If this repository contributes to your research or analysis, please cite the associated academic work:

``` latex
@dataset{ScoutingBrazil2024,
  author       = {Guilherme Fontes and Ricardo Rios},
  title        = {Football Scouting Pipeline --- Performance-to-Cost Player Analysis},
  year         = {2026},
  publisher    = {Federal University of Bahia (UFBA)},
}
```

------------------------------------------------------------------------

## 📃 License

This project is licensed under the **MIT License**.