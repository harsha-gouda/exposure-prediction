# Exposure Prediction GNN

AI-driven tool to infer chemical exposures (food, drugs, personal care products, microbial sources) from human LC-MS/MS metabolomics data using Graph Attention Networks (GAT).

Based on the Schmidt AI in Science proposal: **"Learning molecular fingerprints to decode human chemical exposure"**

---

## Overview

Existing tools (foodMASST, microbeMASST, etc.) trace one molecule at a time. This project leverages **thousands of molecular signatures simultaneously** detected in a single metabolomics sample to reconstruct exposure sources from blood, urine, or fecal samples.

### Key results (proof of concept)
- Mean AUC **0.9535** across 5-fold cross-validation on dietary exposure classification
- Trained on public metabolomics data from GNPS/MassIVE, MetaboLights (MTBLS), and Metabolomics Workbench (NMDR)

---

## How It Works

### Graph construction
A heterogeneous graph is built per metadata variable with three node/edge types:

| Node type | Features |
|---|---|
| `compound` | 2048-bit Morgan fingerprints (ECFP4) |
| `metadata_value` | Learnable embeddings (e.g. "Alzheimer's disease", "Male") |

| Edge type | Role | Weight |
|---|---|---|
| `compound → observed_in → metadata_value` | Message passing | log(obs_count) + log(odds ratio) |
| `compound → similar_to → compound` | Structural context | Tanimoto similarity (k=5, threshold=0.7) |
| `compound → specific_to → metadata_value` | Supervised training | soft label = sigmoid(log OR) |

### Model architecture
- **Encoder**: 3-layer Heterogeneous GAT (8 attention heads, 256-dim embeddings)
- **Decoder**: Multi-interaction MLP — concatenation + element-wise product + difference + Hadamard product → residual blocks → scalar score

### Training
- 5-fold cross-validation on `specific_to` edges
- **Soft OR labels**: training targets are `sigmoid(log_OR)` — compounds with OR > 1 get label > 0.5, OR < 1 get label < 0.5. No hard cutoff.
- Loss: binary cross-entropy with soft labels (positives) vs 0 (synthetic negatives)
- Negative sampling ratio: 3.0 (3 negatives per positive)
- Early stopping: patience = 10 epochs on val AUC
- Optimizer: AdamW (lr=1e-3, weight decay=1e-4)

### Inference
- Scores all observed (compound, label) pairs with min\_count ≥ 10
- **Specificity-normalized ranking**: compounds are ranked by `score − mean_score_across_all_labels`, surfacing label-specific biomarkers rather than ubiquitous metabolites

---

## Variables Trained

| Variable | Description |
|---|---|
| `SampleType` | Food, animal, plant, environmental, etc. |
| `DOIDCommonName` | Disease ontology (Alzheimer's, diabetes, etc.) |
| `UBERONBodyPartName` | Anatomical source (blood, urine, feces, etc.) |
| `HealthStatus` | Healthy vs. diseased |
| `Country` | Geographic origin of sample |
| `BiologicalSex` | Male / Female |

---

## Repository Structure

```
exposure_prediction/
├── configs/
│   └── default.yaml              # All hyperparameters
├── src/
│   ├── data/
│   │   ├── db_loader.py          # Load edges from parquet cache
│   │   ├── export_edges.py       # One-time SQLite → parquet ETL
│   │   ├── fingerprint_utils.py  # Morgan FP decoding, Tanimoto KNN
│   │   └── graph_builder.py      # Build HeteroData graphs
│   ├── models/
│   │   ├── configs.py            # ModelConfig dataclass
│   │   ├── encoders.py           # HeteroGATEncoder
│   │   ├── decoders.py           # Link prediction head
│   │   └── hetero_gat.py         # HeteroLinkPredModel
│   ├── train/
│   │   └── link_prediction_kfold.py  # K-fold training loop
│   ├── inference/
│   │   ├── predict_top_compounds.py  # Top-N predictions per label
│   │   └── export_db.py              # Full export to SQLite lookup DB
│   └── utils/
│       ├── config.py             # Config loading
│       └── plot_training.py      # Training curve plots
├── run_pipeline.py               # Full pipeline orchestrator
├── run_commands.txt              # Step-by-step commands
└── data/                         # Generated (not tracked in git)
    ├── cache/                    # Parquet exports + graph .pt files
    ├── models/                   # Trained model checkpoints
    ├── predictions/              # CSV predictions + SQLite DB
    └── plots/                    # Training curve PNGs
```

---

## Quickstart

### Prerequisites
```bash
pip install torch torch-geometric rdkit pandas numpy scikit-learn pyarrow
```

### Run the full pipeline
```bash
# All steps: build graphs → train → export to SQLite
PYTHONPATH=. python run_pipeline.py --num-threads 48 --parallel-folds 5 --neg-ratio 3.0 --min-count 10

# Skip steps already done
PYTHONPATH=. python run_pipeline.py --skip-graphs --skip-train --min-count 10

# Specific variables only
PYTHONPATH=. python run_pipeline.py --variables DOIDCommonName BiologicalSex --num-threads 48
```

### Run steps individually

**1. Export edges from SQLite (one-time)**
```bash
PYTHONPATH=. python src/data/export_edges.py
```

**2. Build graph for a variable**
```bash
PYTHONPATH=. python src/data/graph_builder.py --variable DOIDCommonName \
    --parquet-dir data/cache --out-dir data/cache --min-obs 10
```

**3. Train model**
```bash
PYTHONPATH=. python src/train/link_prediction_kfold.py --variable DOIDCommonName \
    --graph-dir data/cache --save-dir data/models \
    --n-folds 5 --epochs-per-fold 50 --early-stopping-patience 10 \
    --num-threads 48 --parallel-folds 5 --device cpu
```

**4. Export top-N predictions (CSV)**
```bash
PYTHONPATH=. python src/inference/predict_top_compounds.py --variable DOIDCommonName \
    --top-n 50 --min-count 10
```

**5. Export all predictions to SQLite**
```bash
PYTHONPATH=. python src/inference/export_db.py \
    --db-path data/predictions/exposure_predictions.db --min-count 10
```

---

## SQLite Lookup Database

The export produces a single `exposure_predictions.db` designed as a backend for web-based lookup:

```sql
-- Find all diseases associated with a molecule
SELECT variable, label, score, specificity_score, odds_ratio, sample_count
FROM predictions
WHERE smiles = '<smiles>'
ORDER BY specificity_score DESC;

-- Find top biomarker compounds for a disease
SELECT compound_name, smiles, score, specificity_score, odds_ratio, sample_count
FROM predictions
WHERE variable = 'DOIDCommonName' AND label = 'Alzheimer''s disease'
ORDER BY specificity_score DESC
LIMIT 50;
```

### Schema
| Table | Description |
|---|---|
| `predictions` | One row per (variable, label, smiles) — primary key |
| `compounds` | Deduplicated compound metadata |
| `variables` | Export metadata (n_labels, n_compounds, timestamp) |

Indexes are built on `smiles`, `variable`, `(variable, label)`, and `specificity_score` for fast web queries.

---

## Configuration

All parameters are in [`configs/default.yaml`](configs/default.yaml):

```yaml
data:
  tanimoto_threshold: 0.7
  tanimoto_k: 5              # Tanimoto KNN neighbours per compound

model:
  embedding_dim: 256
  hidden_dim: 256
  num_layers: 3
  num_heads: 8
  dropout: 0.1

training:
  n_folds: 5
  epochs_per_fold: 50
  lr: 0.001
  weight_decay: 0.0001
  neg_sampling_ratio: 3.0    # negatives per positive edge
  early_stopping_patience: 10
```

---

## Data Sources

Training data comes from public metabolomics repositories with harmonised metadata:

- [GNPS/MassIVE](https://gnps.ucsd.edu)
- [MetaboLights (MTBLS)](https://www.ebi.ac.uk/metabolights/)
- [Metabolomics Workbench (NMDR)](https://www.metabolomicsworkbench.org/)

Metadata indexing follows the ReDU framework. Spectral matches use cosine similarity ≥ 0.7 against the GNPS spectral library.

---

## References

1. Abiead et al. *Enabling pan-repository reanalysis for big data science of public metabolomics data.* Nat Commun 16, 4838 (2025).
2. West et al. *foodMASST a mass spectrometry search tool for foods and beverages.* npj Sci. Food 6, 22 (2022).
3. Zuffa et al. *microbeMASST: a taxonomically informed mass spectrometry search tool.* Nat. Microbiol. 9, 336–345 (2024).
4. Buterez et al. *An end-to-end attention-based approach for learning on graphs.* Nat. Commun. 16, 5244 (2025).
5. Rogers & Hahn. *Extended-Connectivity Fingerprints.* J. Chem. Inf. Model. 50, 742–754 (2010).
