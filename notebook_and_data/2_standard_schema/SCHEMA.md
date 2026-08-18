# Standard Schema — Football Scouting Pipeline

This document defines the data contract expected by
`3_modeling/clustering_scoring_pipeline.ipynb`. Any dataset that follows
this schema — regardless of league, season, or source — can be fed
directly into the modeling pipeline without modification.

The schema is instantiated as an Excel file (e.g., `players_dataset.xlsx`)
with **four sheets**, one per position group: `FW`, `MF`, `DF`, `GK`.
See `schema_template.xlsx` for an empty file with the exact headers
below. Column order does not matter — only column **names** must match
exactly.

------------------------------------------------------------------------

## Required columns (all sheets)

| Column | Required? |
|---|---|
| `Player` | **Required** — identifies players in all outputs |
| `Minutes Played` | **Required** — used for the minimum-minutes filter |
| `Market Value (in millions of euros)` | **Required** — denominator in the cost-benefit and hybrid-score formulas |
| `Player ID` | Recommended (disambiguates same-name players) |

All other columns are **optional**. DBSCAN, PCA, and correlation
analysis work with whatever numeric columns are present.

------------------------------------------------------------------------

## Columns used by the built-in `performance_*` formulas

Each position's score formula only uses the columns listed in its
corresponding weights dictionary at the top of that position's section
in `3_modeling/clustering_scoring_pipeline.ipynb` (`weights_fw`,
`weights_mf`, `weights_df`, `weights_gk`). Any column present in your
data but not in that dictionary is simply ignored by the score (it
still participates in clustering); any dictionary key missing from
your data is skipped automatically — the formulas use
`sum(df[col] * w for col, w in weights.items() if col in df.columns)`,
so **no column is strictly required** for the formulas to run.

If you remove a column from your dataset entirely, or add a new
derived one (e.g., a rate replacing two correlated raw columns — see
below), just update the relevant `weights_*` dictionary to match.

The full list of available metadata, outfield, and goalkeeper-specific
columns is provided in `schema_template.xlsx` (one sheet per position).
The ten goalkeeper-specific columns (`Goals Against/90`, `Saves/90`,
`Clean Sheets/Complete Matches Played`,
`Non-Clean Sheets/Complete Matches Played`, `Penalties Allowed`,
`Penalties Saved`, `Post-Shot Expected Goals/90`,
`Not Stopped Crosses/90`, `Crosses Stopped/90`,
`Defensive Actions Outside Penalty Area/90`) only appear in the `GK` sheet.

------------------------------------------------------------------------

## Derived (feature-engineered) columns

Computed inside the notebook for `FW`/`MF`, replacing raw inputs —
**do not** include these in your input file, they are generated
automatically:

| Derived column | Computed from | Used by |
|---|---|---|
| `Successful Take-Ons Rate` | `Successful Take-Ons/90`, `Unsuccessful Take-Ons/90` | FW, MF |
| `Aerials Won Rate` | `Aerials Won/90`, `Aerials Lost/90` | FW |
| `Shots on Target Rate` | `Shots on Target/90`, `Shots off Target/90` | MF |

------------------------------------------------------------------------

## Adapting to a new data source

- Missing an optional column? Just omit it — the pipeline treats it as
  unavailable and adjusts automatically (see above). No need to fill
  with `0`.
- Want to add a new derived rate (e.g., to resolve a high-correlation
  pair specific to your data)? Add the computation in the relevant
  position's "Feature Engineering" cell, then add it (with a weight)
  to that position's `weights_*` dictionary.
- Want to exclude a column from training (e.g., irrelevant to your
  scouting criteria, or highly correlated in your dataset)? Simply
  drop it from `training_columns` before the DBSCAN grid search — no
  need to touch `weights_*` unless the column is also part of a
  `performance_*` formula.
- Prefer not to edit code at all? The Streamlit dashboard
  (`dashboard/`) lets you upload your own `players_dataset.xlsx` and
  perform column exclusion, correlation-based filtering, and weight
  adjustment directly in the interface — no notebook editing required.
  The dashboard still expects the file to follow this schema.
- A player who played for more than one club in the same competition
  should appear as a **single row**, with all "/90" and count-based
  statistics summed across clubs (as done for the FBRef/Transfermarkt
  example in `1_data_ingestion/`) — not as separate rows per club.
- One row per player, per season, per sheet (position group). A player
  eligible for multiple positions should appear in each relevant sheet.