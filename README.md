# Optical Flow and Temporal Modelling for Human iPSC-Derived Cardiomyocyte Phenotyping

Phase-contrast microscopy captures cardiomyocyte motion without fluorescent labels. This project asks whether short recordings contain enough motion information to distinguish visually annotated phenotypes in fields of view (FOVs) held out from training.

The revised manuscript introduces a dataset collected in the **Bioscience Laboratory at the University of East London** and evaluates a compact Feature Transformer on optical-flow and region-of-interest (ROI) descriptors.

## Revised manuscript at a glance

| Study component | Revised analysis |
| --- | --- |
| Acquisition | 16 source videos, with 15 FOVs contributing model sequences |
| Modelling cohort | 448 sequences: 82 Healthy, 41 Aged, and 325 Damaged |
| Temporal input | Nine frames sampled at 5 Hz, yielding eight transitions over 1.6 seconds |
| Feature input | Eight motion descriptors and two ROI geometry descriptors per transition |
| Evaluation | Five FOV-grouped outer folds repeated across five seeds, with model selection inside the training folds |

## Workflow block diagram

**Figure 1a. Motion extraction and feature construction.** Phase-contrast recordings are annotated and tracked, then converted to optical-flow and ROI descriptors. The dashed branch shows the flow-patch input evaluated in the ablation.

[![Figure 1a: Source recordings, ROI tracking, optical flow, and descriptor construction](docs/figures/workflow-panel-a.png)](docs/figures/workflow-panel-a.png)

**Figure 1b. Temporal classification.** The Feature Transformer embeds the descriptor sequence, encodes its temporal structure, and pools the resulting tokens to predict the three visual phenotype categories. The attention illustrations are schematic.

[![Figure 1b: Feature embedding, Transformer encoder, attention pooling, and phenotype classification](docs/figures/workflow-panel-b.png)](docs/figures/workflow-panel-b.png)

The eight motion descriptors are mean, standard deviation, maximum, minimum, and median flow magnitude, active-pixel ratio, motion entropy, and direction variability. The two geometry descriptors are ROI area and aspect ratio. All sequences from an FOV stay together within each outer split. Feature scaling, hyperparameter selection, and early stopping use data from the training partition.

## Results reported in the revised manuscript

| Model or comparison | Accuracy | Macro-F1 | Macro-AUC |
| --- | ---: | ---: | ---: |
| Feature Transformer, full input | 0.838 ± 0.037 | 0.597 ± 0.059 | 0.856 ± 0.073 |
| Majority-class baseline | 0.729 | 0.281 | — |
| DIS optical flow | 0.836 ± 0.073 | 0.574 ± 0.111 | 0.856 ± 0.063 |
| Native-resolution feature extraction | 0.805 ± 0.085 | 0.607 ± 0.102 | 0.881 ± 0.073 |
| Motion descriptors only | 0.858 ± 0.054 | 0.639 ± 0.108 | 0.902 ± 0.064 |
| ROI geometry only | 0.753 ± 0.083 | 0.525 ± 0.092 | 0.786 ± 0.094 |

Model values are means ± standard deviations over the matched fold–seed runs. The full model achieved mean one-vs-rest AUCs of **0.966 for Healthy**, **0.649 for Aged**, and **0.953 for Damaged**. Mean recall for Aged was **0.21**. The labels describe expert-assigned visual categories, and the study did not establish their biological correspondence to cellular ageing.

Optical-flow validation included frame warping against a zero-motion baseline, forward–backward consistency, and synthetic displacements. Feature extraction succeeded on all eight independent recordings. Those recordings lacked matching phenotype labels for evaluating classifier performance. [Independent recordings on Zenodo](https://doi.org/10.5281/zenodo.6917163)

## Published result files

| Analysis | Files |
| --- | --- |
| Grouped classification | [Summary across runs](results/cbm-r2/01_perclass_metrics/summary_mean_sd.csv) · [Per-class AUC by fold and seed](results/cbm-r2/01_perclass_metrics/per_class_auc.csv) |
| Optical-flow validation | [Estimator comparison](results/cbm-r2/02_flow_validation/flow_validation_summary.csv) |
| Sensitivity and ablation | [Paired comparisons](results/cbm-r2/03_retrain/comparison_vs_paper.csv) · [Primary model](results/cbm-r2/03_retrain/repro_all/run_metrics.csv) · [DIS](results/cbm-r2/03_retrain/flow_dis_all/run_metrics.csv) · [Native resolution](results/cbm-r2/03_retrain/native_res_all/run_metrics.csv) · [Motion only](results/cbm-r2/03_retrain/ablation_motion_only/run_metrics.csv) · [ROI geometry only](results/cbm-r2/03_retrain/ablation_geometry_only/run_metrics.csv) |
| Feature distributions | [Class-wise medians, quartiles, and descriptive statistics](results/cbm-r2/07_class_distributions/class_distributions.csv) |

Each run-metrics file contains 25 fold-and-seed rows. These outputs support checking the reported summary statistics and ablation results.

## Code and data availability

| Public repository item | Contents |
| --- | --- |
| [Predictive modelling notebook](Predictive_Modelling_only_86%25.ipynb) | Earlier 18-feature Transformer experiment using a stratified sequence split. It consumes precomputed features. |
| [Earlier results figure](docs/figures/results_overview.png) | Held-out confusion matrix and ROC curves from the committed earlier notebook run. |

The [revision scripts](scripts/) implement the grouped 10-feature evaluation and supporting analyses. The earlier notebook remains available as a separate experiment.

| Revision file | Purpose |
| --- | --- |
| [01_perclass_metrics.py](scripts/01_perclass_metrics.py) | Per-class metrics and confusion matrices from saved grouped predictions |
| [02_flow_validation.py](scripts/02_flow_validation.py) | Optical-flow validation using real and synthetic frame pairs |
| [03_retrain.py](scripts/03_retrain.py) | FOV-grouped retraining and out-of-fold prediction export |
| [04_compare_runs.py](scripts/04_compare_runs.py) | Paired comparisons of the primary and alternative runs |
| [05_extract_features.py](scripts/05_extract_features.py) | Feature extraction for optical-flow and resolution comparisons |
| [06_checks.py](scripts/06_checks.py) | Frame export, optical-flow settings, and per-class AUC checks |
| [10_class_distributions.py](10_class_distributions.py) | Descriptive feature summaries by visual phenotype |

The Figure 1 asset scripts are also available. They generate intermediate microscopy and descriptor illustrations from authorised local inputs. The repository includes the rendered panels used in the README.

| Figure 1 script | Purpose |
| --- | --- |
| [07_figure1_assets.py](scripts/07_figure1_assets.py) | Original ROI, flow and descriptor assets with a provenance CSV |
| [08_figure1_assets_v2.py](scripts/08_figure1_assets_v2.py) | Updated Healthy example based on the earlier provenance record |
| [09_figure1_assets_v3.py](scripts/09_figure1_assets_v3.py) | Alternative Healthy example selected for stronger motion, with its own provenance |

The scripts retain their original Windows paths. To run them locally, point the input and output paths to your own analysis folders. The repository includes analysis code and aggregate results for the revision. The microscopy dataset, annotations, grouped split definitions, cached features, sequence-level predictions, and final model weights are not included. The earlier notebook’s 86.1% test accuracy belongs to its own evaluation and should be cited with that protocol.

To run the earlier notebook, supply the expected per-frame-pair feature CSV, `merged_dataset_with_updated_entropy.csv`, and set its path in `load_and_prepare`. The notebook was developed in Google Colab with PyTorch, pandas, NumPy, scikit-learn, Matplotlib, and Seaborn. In-house microscopy data access is subject to a University of East London data-use agreement.

## Related projects

- [Cardiomyocyte cell motion analysis](https://github.com/datascintist-abusufian/Cardiomyocyte-cell-motion-analysis)
- [Cardiomyocyte ageing nucleus data analysis](https://github.com/datascintist-abusufian/Cardiomyocyte-Ageing-Nucleus-Data-Analysis)
- [triFuse-pytorch](https://github.com/datascintist-abusufian/triFuse-pytorch)

## Citation

Earlier conference abstract: *Advanced transformer-based AI framework for early detection and prediction of cardiomyocyte ageing and injury using motion phenotyping*. Heart. 2025;111(Suppl 3):A269–A271.

**Md Abu Sufian**, PhD researcher, University of East London. [Research website](https://www.abusufian.dev) · [GitHub profile](https://github.com/datascintist-abusufian)
