# MOEA/D-SAWA — supplementary figures

Supplementary material for the paper *MOEA/D-SAWA: Surrogate-Assisted Weight
Adaptation*, submitted to EMO 2027. Anonymized for double-blind review.

The paper reports results on 45 problems but only has room to show a few.
This repository contains the same figures for **all** of them.

## Contents

| File | Problems | Content |
|---|---|---|
| `hv_convergence_2obj.pdf` | 26 bi-objective | Hypervolume against generations, all five algorithms |
| `hv_convergence_3obj.pdf` | 19 tri-objective | Same, for three objectives |
| `Pareto_fronts_2D.pdf` | 26 bi-objective | Final approximation sets, one panel per algorithm |
| `Pareto_fronts_3D.pdf` | 19 tri-objective | Same, for three objectives |

Algorithms in every figure: MOEA/D-SAWA (proposed), MOEA/D, RVEA, NSGA-III
and MOEA/D-AWA.

## How to read the convergence figures

- Each panel is one problem; the solid line is the **median over 31
  independent runs** and the shaded band is the interquartile range.
- **Lower is always better**, in every panel. Two quantities are plotted,
  and each panel's y-axis label says which one it is:
  - `HV gap` — distance to the known optimal hypervolume, where a reference
    front is available.
  - `HV, inverted` — the raw hypervolume, where no reference front exists.
    Larger is better for this quantity, so **the axis is inverted** to keep
    "lower is better" true everywhere.
- The y-axis is logarithmic where the values span more than one decade and
  linear otherwise; the axis label states which.
- The dashed vertical line marks the first weight update of the proposed
  method.

## How to read the Pareto-front figures

- Rows are problems, columns are algorithms, and all panels in a row share
  the same axes, so shapes are directly comparable across a row.
- Each panel shows the **run with median hypervolume** out of the 31, and
  only its non-dominated points.
- The true Pareto front, where known, is drawn in grey behind the points.
- Tick marks and axis names appear once per row, on the leftmost panel; all
  panels in that row use the same scale.

The PDFs are tall. Download them rather than reading them in the GitHub
preview.
