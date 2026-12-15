# CCER: Evidence-Guided Routing of Context-Specific Corrections for Vessel Trajectory Prediction in Maritime IoT

The EnvShip Track A experiments use 30 observed vessel positions from Automatic Identification System (AIS) reports to forecast the next 10 minutes at 20-second intervals (30 steps).

## Main results

Table II of the paper reports results for models trained and evaluated separately on Piraeus and DMA. The selected rows below show average displacement error (ADE) over all 30 steps and final displacement error (FDE) at 10 minutes. Both are in meters. Lower is better.

| Model | Piraeus ADE ↓ | Piraeus FDE ↓ | DMA ADE ↓ | DMA FDE ↓ |
| --- | ---: | ---: | ---: | ---: |
| Constant Velocity | 206.663 | 515.338 | 97.349 | 241.192 |
| Dead Reckoning | 192.506 | 493.729 | 90.626 | 229.562 |
| Random Forest | 179.108 | 434.741 | 95.587 | 243.789 |
| LSTM | 172.419 | 411.314 | 91.081 | 228.103 |
| TCN | 164.777 | 400.584 | 86.216 | 219.387 |
| Transformer-NAR | 177.765 | 412.493 | 95.380 | 234.885 |
| iTransformer | 155.655 | 380.489 | 88.588 | 221.066 |
| LSTM + CCER | 133.193 | 303.188 | 81.215 | 193.643 |
| TCN + CCER | 128.950 | 298.500 | 76.337 | **184.223** |
| iTransformer + CCER | **122.880** | **286.594** | **75.968** | 185.903 |

For each backbone, CCER reduced both errors on both datasets relative to the independently trained history-only baseline. iTransformer + CCER had the lowest ADE in both regions and the lowest FDE on Piraeus. TCN + CCER had the lowest FDE on DMA.

In one Piraeus test window (Fig. 7d), the 10-minute endpoint error was **11.32 m** for TCN + CCER, 32.69 m for TCN with feature concatenation, and 132.30 m for the history-only TCN.

## Reproduce the experiments

The release supports LSTM, TCN, and iTransformer, each with a history-only baseline and a CCER configuration.

### 1. Install

Use Python 3.10 or later and PyTorch 2.5 or later. Install the PyTorch build for your device, then run these commands from the repository root.

```bash
python -m pip install -e .
python -m vessel_prediction --help
```

### 2. Prepare the data

Download the Piraeus or DMA Track A files from the [EnvShip dataset release](https://huggingface.co/datasets/mark000071/envship_v2_datasets). Keep the data outside the repository. Set `TRACK` to the regional directory and `QUALITY` to a new or empty directory for the prepared files.

```bash
REGION=piraeus
TRACK=/path/to/piraeus_track_v1
QUALITY=/path/to/derived/piraeus_neighbor_v2
```

For DMA, set `REGION=dma`, point `TRACK` to `dma_track_v1`, and use a separate `QUALITY` directory.

| Input | Path under `TRACK` |
| --- | --- |
| Trajectories | `{train,val,test}/part-000.csv.gz` |
| Optional augmented files | `context_v1/augmented/{train,val,test}/part-000.csv.gz` |
| Raster files | `context_v1/environment/rasters/{train,val,test}/{sample_ids,signed_dist_shore,signed_dist_nav}.npy` |
| Snapshot files | `context_v1/social/_snapshot_buckets/snapshots-*.csv.gz` |

Use the official release for the sample index files. Prepare the neighbor data once per region. Skip this step if `QUALITY` already contains the quality-v2 files at `{train,val,test}/neighbors.npz`.

```bash
python -m vessel_prediction.prepare_neighbors \
  --track-root "$TRACK" --output "$QUALITY"
```

### 3. Check the evaluation splits

Use `--osm-screen` for both training and testing to match the paper. The offline shoreline screen uses both observed and labeled future positions to select eligible windows. The model receives no future positions as inputs. Normalization statistics come from the training split.

| Region | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Piraeus | 47,797 | 5,988 | 5,974 |
| DMA | 119,117 | 14,878 | 14,888 |

If you have the exact split IDs, replace `--osm-screen` in both commands below with `--subset-root /path/to/subsets`. The directory must contain `{train,val,test}.txt` or `{train,val,test}/part-000.csv.gz`.

### 4. Train and evaluate

This example trains two TCN models independently on the same split. The `none` run uses AIS history alone, and the `all` run uses CCER. Set `BACKBONE` to `lstm` or `itransformer` to repeat the comparison with another backbone.

```bash
BACKBONE=tcn
for MODE in none all; do
  RUN="runs/$REGION-$BACKBONE-$MODE"

  python -m vessel_prediction train \
    --region "$REGION" --backbone "$BACKBONE" --contexts "$MODE" \
    --track-root "$TRACK" --quality-root "$QUALITY" \
    --osm-screen --output "$RUN" || break

  python -m vessel_prediction test \
    --checkpoint "$RUN/best.pt" \
    --track-root "$TRACK" --quality-root "$QUALITY" \
    --osm-screen --predictions "$RUN/test_forecasts.npz" || break
done
```

Use a new or empty output directory for each training run. Each run saves its configuration in `run.json`, epoch metrics in `history.csv`, and the validation-selected checkpoint in `best.pt`. Testing reports ADE and FDE on the held-out split. Omit `--predictions` to skip saving forecasts.

### Training defaults

| Configuration | Maximum epochs | Batch size | Initial learning rate |
| --- | ---: | ---: | ---: |
| LSTM, history-only or CCER | 80 | 128 | 0.0003 |
| TCN + CCER | 80 | 128 | 0.0003 |
| TCN, history-only on Piraeus | 80 | 128 | 0.0003 |
| TCN, history-only on DMA | 80 | 256 | 0.0005 |
| iTransformer, history-only or CCER | 100 | 256 | 0.0005 |

The default seed is 1. History-only TCN and iTransformer runs use early stopping. This release initializes some parameters in a different order, so retraining can produce different results from the archived runs even with the same seed.

## Attribution and license

The code is released under the [MIT license](LICENSE). The included [iTransformer components](https://github.com/thuml/iTransformer) retain their [original license](vessel_prediction/models/itransformer_reference/LICENSE). The [source revision](vessel_prediction/models/itransformer_reference/provenance.json) is recorded in the repository. The EnvShip dataset is subject to its own terms.
