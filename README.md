# Learning context-specific corrections for evidence-guided vessel trajectory prediction

We predict vessel trajectories by refining a forecast from AIS history with map geometry, nearest-port distance, and neighboring-vessel states. The framework supports LSTM, TCN, and iTransformer backbones and forecasts 30 future positions from 30 observed positions at 20-second intervals on EnvShip Track A.

## Method

![Framework overview showing the motion backbone, context candidate learning, map aggregation, and candidate supervision](assets/method-overview.png)

1. **Base forecast.** The target vessel's AIS history produces a base trajectory and prediction features. The figure illustrates the TCN implementation. The release also includes LSTM and iTransformer backbones. [Backbone implementation](vessel_prediction/models/backbones.py)
2. **Context Candidate Learning Module (CCLM).** Each source proposes a separate correction to the same base trajectory. The map branch samples signed-distance fields around the base path. The neighbor branch extrapolates observed neighboring vessels from the prediction origin. Both branches aggregate features using motion-conditioned relevance and reliability gates. A separate MLP encodes the nearest-port distance. [Map branch](vessel_prediction/models/map_context.py) · [Neighbor branch](vessel_prediction/models/neighbor.py)
3. **Evidence-Guided Selective Routing Module (ESRM).** At each forecast step, the router scores a proposed correction using its candidate motion and evidence from the corresponding source. Masked softmax assigns weights to the available corrections and an always-available zero-correction route. The weighted sum is added to the base forecast. [Candidate heads and routing](vessel_prediction/models/framework.py)
4. **Candidate Auxiliary Supervision (CAS).** During training, valid candidates are supervised directly against the reference trajectory with a masked Huber loss. [Training objective](vessel_prediction/training.py)

## Reproduce the experiments

### Install

Use Python 3.10 or newer. Install a PyTorch build for the intended device, then install the package from this directory.

```bash
python -m pip install -e .
python -m vessel_prediction --help
```

### Prepare the data

Download the Track A files for Piraeus or DMA from the [EnvShip dataset release](https://huggingface.co/datasets/mark000071/envship_v2_datasets). Keep them outside this repository. Set `TRACK` to the regional trajectory directory, such as `piraeus_track_v1` or `dma_track_v1`, containing the following paths.

| Input | Path under `TRACK` |
| --- | --- |
| Trajectories and nearest-port distance | `{train,val,test}/part-000.csv.gz` |
| Augmented trajectory ordering, used when available | `context_v1/augmented/{train,val,test}/part-000.csv.gz` |
| Sample index and SDF channels in meters | `context_v1/environment/rasters/{train,val,test}/{sample_ids,signed_dist_shore,signed_dist_nav}.npy` |
| Endpoint snapshot buckets for neighbor preparation | `context_v1/social/_snapshot_buckets/snapshots-*.csv.gz` |

The raster index follows EnvShip's object-array format. Use index files from the trusted dataset release. Raster channels are memory-mapped, and only the required samples are read. Port distances are read from `port_nearest_dist_km`, transformed with `log1p`, and standardized over valid training records. Trajectory normalization also uses the training split. Input history channels are `x_m`, `y_m`, `vx_mps`, `vy_mps`, `sog_kn`, and `tod_sin` in that order. A missing context record can be represented by a false validity mask.

Prepare the neighbor inputs once per region if enabling `neighbor`. Set `QUALITY` to an external output directory. Existing quality-v2 sidecars can be used directly.

```bash
export TRACK=/path/to/piraeus_track_v1
export QUALITY=/path/to/derived/piraeus_neighbor_v2
python -m vessel_prediction.prepare_neighbors --track-root "$TRACK" --output "$QUALITY"
```

The script writes `{train,val,test}/neighbors.npz`. Each archive contains `sample_id`, `features` with shape `(N, 10, 26)`, and `mask` with shape `(N, 10)`. The generated manifest specifies the feature order. The builder uses snapshots at the last observed timestamp and preserves explicit indicators for unknown report ages and interpolation flags.

Use `--osm-screen` on both training and test commands for the paper's shoreline-screened cohort. With the original `context_v1` maps, the expected train/validation/test counts are **47,797 / 5,988 / 5,974** for Piraeus and **119,117 / 14,878 / 14,888** for DMA. The screen uses observed and labeled future positions to select the offline evaluation cohort. These checks are outside the predictor. Use `--subset-root` in place of `--osm-screen` to provide exact split IDs in `{train,val,test}.txt` or subset CSVs in `{train,val,test}/part-000.csv.gz`. `--context-root` overrides `TRACK/context_v1`.

### Train and evaluate

Select `--backbone lstm`, `--backbone tcn`, or `--backbone itransformer`. Use `--contexts none` for an independently trained history-only predictor and `--contexts all` for the full framework. Use `--contexts map`, `--contexts port`, or `--contexts neighbor` for a single source. Space-separated selections such as `--contexts map port` are also supported. For DMA, set `--region dma` and use the corresponding external trajectory and quality paths.

```bash
# Independently train a history-only TCN.
python -m vessel_prediction train --backbone tcn --region piraeus --contexts none \
  --track-root "$TRACK" --osm-screen --output runs/piraeus-tcn-history

# Train the framework with all three context sources.
python -m vessel_prediction train --backbone itransformer --region piraeus --contexts all \
  --track-root "$TRACK" --quality-root "$QUALITY" --osm-screen --output runs/piraeus-itransformer-all

# Evaluate the validation-selected checkpoint on the held-out split.
python -m vessel_prediction test --checkpoint runs/piraeus-itransformer-all/best.pt \
  --track-root "$TRACK" --quality-root "$QUALITY" --osm-screen \
  --predictions runs/piraeus-itransformer-all/test_forecasts.npz
```

Training uses only `train` and `val`. Each run saves hyperparameters, epoch metrics, and the best checkpoint, including training-set normalization. The test command reports ADE and FDE in meters. Optional NPZ predictions store sample IDs, predicted and reference positions in meters, and the per-step routing weights for the framework in **Map, Port, Neighbor, Null** order. `--device auto` selects CUDA when available and CPU otherwise. `--epochs 1 --limit 8 --batch-size 2 --device cpu` is a small training smoke run.

### Experiment settings

| Configuration | Epoch budget | Batch size | Initial LR |
| --- | ---: | ---: | ---: |
| LSTM history-only or framework | 80 | 128 | 0.0003 |
| TCN framework | 80 | 128 | 0.0003 |
| TCN history-only, Piraeus | 80 | 128 | 0.0003 |
| TCN history-only, DMA | 80 | 256 | 0.0005 |
| iTransformer history-only or framework | 100 | 256 | 0.0005 |

The default seed is 1. The TCN and iTransformer history-only recipes use early stopping. For DMA, the history-only iTransformer loss includes the original 1.3 multiplier.

The release uses the original model computations in a smaller module layout. Backbone initialization is preserved, while newly initialized context layers use the construction order of this release. Archived context checkpoints use the original module layout. Re-training from this package can therefore differ numerically from the archived paper runs even at the same seed.

## Main results

Results from Table 2 of the paper compare the history-only baselines with the full Map + Port + Neighbor framework on Piraeus and DMA. ADE averages displacement over the ten-minute forecast, and FDE measures displacement at the final step. Both are in meters.

| Method | Context | Piraeus ADE ↓ | Piraeus FDE ↓ | DMA ADE ↓ | DMA FDE ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| Constant Velocity | None | 206.663 | 515.338 | 97.349 | 241.192 |
| Dead Reckoning | None | 192.506 | 493.729 | 90.626 | 229.562 |
| Random Forest | None | 179.108 | 434.741 | 95.587 | 243.789 |
| LSTM | None | 172.419 | 411.314 | 91.081 | 228.103 |
| TCN | None | 164.777 | 400.584 | 86.216 | 219.387 |
| Transformer-NAR | None | 177.765 | 412.493 | 95.380 | 234.885 |
| iTransformer | None | 155.655 | 380.489 | 88.588 | 221.066 |
| LSTM + Ours | Map + Port + Neighbor | 133.193 | 303.188 | 81.215 | 193.643 |
| TCN + Ours | Map + Port + Neighbor | 128.950 | 298.500 | 76.337 | **184.223** |
| iTransformer + Ours | Map + Port + Neighbor | **122.880** | **286.594** | **75.968** | 185.903 |

The full framework lowers both errors relative to the corresponding independently trained history-only predictor for all three backbones on both datasets. On Piraeus, iTransformer + Ours has the lowest ADE and FDE. On DMA, iTransformer + Ours has the lowest ADE and TCN + Ours has the lowest FDE. The release includes the LSTM, TCN, and iTransformer variants shown above.

## Case study

![Four Piraeus TCN cases showing forecast tracks, routing weights over ten minutes, and per-case errors](assets/trajectory-cases.png)

The four selected Piraeus cases compare TCN + Ours with the history-only and feature-concatenation TCNs. The maps show the observed and predicted tracks. The plots below show how routing weights change over the forecast. Map receives the largest weight at the final step in panels (a) and (b). In panel (c), the neighbor weight rises from 43.0% at 20 s to 84.9% at 10 min.

In the last panel (d), the nearest mapped port is 5.68 km from the prediction origin. The null route receives 81.5% of the weight at 20 s, and port distance receives 95.1% at 10 min. The framework's endpoint error is **11.32 m**, compared with 132.30 m for history-only and 32.69 m for feature concatenation. These selected cases illustrate routing behavior on individual forecasts. Basemap © OpenStreetMap contributors.

## Attribution and license

The code is released under the [MIT license](LICENSE). The iTransformer reference components are vendored from the original [iTransformer repository](https://github.com/thuml/iTransformer). Their [license](vessel_prediction/models/itransformer_reference/LICENSE) and [source revision](vessel_prediction/models/itransformer_reference/provenance.json) are included. The external dataset has its own terms.
