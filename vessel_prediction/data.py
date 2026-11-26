"""Load external EnvShip Track A data and align requested inputs by sample ID."""

import csv
import gzip
import json

import numpy as np
from torch.utils.data import Dataset

from .normalizer import GlobalNormalizer


def rows(root, split):
    with gzip.open(
        root / split / "part-000.csv.gz", "rt", encoding="utf-8-sig", newline=""
    ) as file:
        yield from csv.DictReader(file)


def index_ids(ids):
    index = {str(value): i for i, value in enumerate(ids)}
    if len(index) != len(ids):
        raise ValueError("Duplicate sample IDs in a data source")
    return index


def raster_source(context_root, split):
    folder = context_root / "environment" / "rasters" / split
    # The official EnvShip ID index is an object array. Use trusted releases only.
    index = index_ids(np.load(folder / "sample_ids.npy", allow_pickle=True))
    shore = np.load(folder / "signed_dist_shore.npy", mmap_mode="r")
    if shore.shape != (len(index), 128, 128):
        raise ValueError(
            f"Unexpected shoreline raster shape at {folder}: {shore.shape}"
        )
    return folder, index, shore


def xy_fields(row, prefix, dtype=np.float32):
    return tuple(
        np.asarray(json.loads(row[f"{prefix}_{axis}_json"]), dtype=dtype)
        for axis in ("x", "y")
    )


def retained_ids(track_root, context_root, split):
    """Apply the paper's offline OSM screen to the released historical/future positions."""
    _, index, shore = raster_source(context_root, split)
    retained = set()
    for row in rows(track_root, split):
        sid = row["sample_id"]
        xh, yh = xy_fields(row, "hist", np.float64)
        xf, yf = xy_fields(row, "fut", np.float64)
        x, y = np.concatenate((xh, xf)), np.concatenate((yh, yf))
        gx = np.floor((x + 5000.0) / 10000.0 * 128).astype(int)
        gy = np.floor((5000.0 - y) / 10000.0 * 128).astype(int)
        inside = (gx >= 0) & (gx < 128) & (gy >= 0) & (gy < 128)
        if sid not in index:
            continue
        sdf = np.zeros(len(x), dtype=np.float32)
        sdf[inside] = shore[index[sid], gy[inside], gx[inside]]
        inland = sdf < 0
        if sdf.min() >= -30 and not (inland[2:] & inland[1:-1] & inland[:-2]).any():
            retained.add(sid)
    return retained


def port_distances(track_root, split, ids):
    lookup = {}
    wanted = set(ids)
    for row in rows(track_root, split):
        sid = row["sample_id"]
        if sid in wanted:
            try:
                distance = float(row["port_nearest_dist_km"])
            except (ValueError, TypeError):
                distance = np.nan
            lookup[sid] = (
                distance if np.isfinite(distance) and distance >= 0 else np.nan
            )
    return np.array([lookup[sid] for sid in ids], dtype=np.float32)


class TrackSplit(Dataset):
    def __init__(
        self,
        track_root,
        split,
        contexts,
        *,
        context_root=None,
        subset_root=None,
        quality_root=None,
        osm_screen=False,
        plain_csv=False,
        limit=None,
    ):
        context_root = context_root or track_root / "context_v1"
        augmented = context_root / "augmented"
        original = track_root / split / "part-000.csv.gz"
        trajectory_root = (
            track_root
            if plain_csv or not (augmented / split / original.name).is_file()
            else augmented
        )
        selected = None
        if subset_root is not None:
            id_file = subset_root / f"{split}.txt"
            ids = (
                id_file.read_text(encoding="utf-8-sig").splitlines()
                if id_file.is_file()
                else [row["sample_id"] for row in rows(subset_root, split)]
            )
            selected = set(index_ids(ids))
        elif osm_screen:
            selected = retained_ids(track_root, context_root, split)

        history, future, ids, vessels = [], [], [], []
        for row in rows(trajectory_root, split):
            sid = row["sample_id"]
            if selected is not None and sid not in selected:
                continue
            x, y = xy_fields(row, "hist")
            fx, fy = xy_fields(row, "fut")
            sog = np.asarray(json.loads(row["hist_sog_json"]), dtype=np.float32)
            tod = np.asarray(
                json.loads(row["hist_time_of_day_sin_json"]), dtype=np.float32
            )
            history.append(
                np.stack(
                    (x, y, np.gradient(x, 20.0), np.gradient(y, 20.0), sog, tod),
                    axis=-1,
                )
            )
            future.append(np.stack((fx, fy), axis=-1))
            ids.append(sid)
            vessels.append(int(row["mmsi"]))
            if limit is not None and len(ids) >= limit:
                break
        if not ids or (
            limit is None and selected is not None and len(ids) != len(selected)
        ):
            raise ValueError(
                f"{split}: empty split or records missing from the requested subset"
            )
        index_ids(ids)
        self.ids = np.asarray(ids)
        self.vessels = set(vessels)
        self.history, self.target = np.stack(history), np.stack(future)
        if self.history.shape[1:] != (30, 6) or self.target.shape[1:] != (30, 2):
            raise ValueError(f"{split}: expected 30 history and 30 future positions")
        if not np.isfinite(self.history).all() or not np.isfinite(self.target).all():
            raise ValueError(f"{split}: nonfinite trajectory values")
        self.contexts = contexts
        if "map" in contexts:
            raster_dir, index, self.shore = raster_source(context_root, split)
            self.nav = np.load(raster_dir / "signed_dist_nav.npy", mmap_mode="r")
            if self.nav.shape != self.shore.shape:
                raise ValueError(f"{split}: SDF channel sizes differ")
            self.map_index = np.array([index.get(sid, -1) for sid in ids])
        if "port" in contexts:
            self.distance = port_distances(track_root, split, ids)
        if "neighbor" in contexts:
            if quality_root is None:
                raise ValueError(
                    "Neighbor context requires --quality-root with quality-v2 sidecars"
                )
            with np.load(
                quality_root / split / "neighbors.npz", allow_pickle=False
            ) as bundle:
                index = index_ids(bundle["sample_id"])
                aligned = [index[sid] for sid in ids]
                self.social = np.asarray(bundle["features"][aligned], dtype=np.float32)
                self.social_mask = np.asarray(bundle["mask"][aligned], dtype=bool)
            if (
                self.social.shape != (len(ids), 10, 26)
                or self.social_mask.shape != (len(ids), 10)
                or not np.isfinite(self.social).all()
            ):
                raise ValueError(f"{split}: invalid quality-v2 neighbor data")

    def fit(self):
        norm = GlobalNormalizer().fit(self.history)
        stats = None
        if "port" in self.contexts:
            valid = np.isfinite(self.distance)
            values = np.log1p(self.distance[valid])
            stats = (
                (float(values.mean()), max(float(values.std()), 1e-6))
                if len(values)
                else (0.0, 1.0)
            )
        return norm, stats

    def normalize(self, norm, port_stats):
        self.history = norm.transform_hist(self.history)
        self.target_m = self.target
        self.target = norm.transform_future(self.target)
        if "port" in self.contexts:
            self.port_present = np.isfinite(self.distance)
            self.port = np.zeros((len(self), 1), dtype=np.float32)
            valid = self.port_present
            self.port[valid, 0] = (
                np.log1p(self.distance[valid]) - port_stats[0]
            ) / port_stats[1]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        inputs = {}
        if "map" in self.contexts:
            row = self.map_index[i]
            inputs["map_present"] = row >= 0
            inputs["sdf"] = (
                np.stack((self.shore[row], self.nav[row])).astype(np.float32)
                if row >= 0
                else np.zeros((2, 128, 128), dtype=np.float32)
            )
        if "port" in self.contexts:
            inputs.update(port=self.port[i], port_present=self.port_present[i])
        if "neighbor" in self.contexts:
            inputs.update(social=self.social[i], social_mask=self.social_mask[i])
        return self.history[i], self.target[i], inputs
