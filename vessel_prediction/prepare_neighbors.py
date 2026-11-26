"""Build quality-v2 neighbor sidecars from the released endpoint snapshots."""

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

from .data import rows

FEATURE_NAMES = (
    "rel_x_over_3000",
    "rel_y_over_3000",
    "rel_vx_AIS_over_5",
    "rel_vy_AIS_over_5",
    "distance_over_3000",
    "cpa_over_3000",
    "asinh_tcpa_over_600",
    "relative_speed_over_10",
    "absolute_vx_over_5",
    "absolute_vy_over_5",
    "position_valid",
    "neighbor_motion_valid",
    "target_motion_valid",
    "cpa_tcpa_valid",
    "snapshot_offset_over_20",
    "snapshot_time_known",
    "raw_report_age_over_600",
    "raw_report_age_known",
    "neighbor_grid_interpolated",
    "neighbor_grid_flag_known",
    "neighbor_gap_imputed",
    "neighbor_gap_flag_known",
    "target_grid_interpolated",
    "target_grid_flag_known",
    "target_gap_imputed",
    "target_gap_flag_known",
)


@lru_cache(maxsize=65536)
def epoch(text):
    return int(datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp())


def finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def ais_velocity(row, latitude, reference_latitude):
    speed, course = finite(row.get("sog")), finite(row.get("cog"))
    if (
        speed is None
        or course is None
        or not (speed >= 0 and 0 <= course < 360 and abs(latitude) < 89.9)
    ):
        return np.zeros(2), False
    speed *= 0.514444
    angle = math.radians(course)
    return np.array(
        (
            speed
            * math.sin(angle)
            * math.cos(math.radians(reference_latitude))
            / math.cos(math.radians(latitude)),
            speed * math.cos(angle),
        )
    ), True


def endpoint_flags(row):
    flags = []
    for key in ("hist_grid_interp_json", "hist_interp_json"):
        try:
            flags.extend((bool(json.loads(row[key])[-1]), True))
        except (KeyError, ValueError, IndexError, TypeError):
            flags.extend((False, False))
    return tuple(flags)


def snapshot_rows(path, needed_times):
    groups = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            timestamp = epoch(row["timestamp_utc"])
            if timestamp not in needed_times:
                continue
            lat, lon = finite(row.get("lat")), finite(row.get("lon"))
            if (
                lat is not None
                and lon is not None
                and -90 < lat < 90
                and -180 <= lon <= 180
            ):
                groups[timestamp].append((int(row["mmsi"]), lat, lon, row))
    return groups


def populate(group, targets, features, masks, flags, timestamp):
    identities = np.array([record[0] for record in group])
    latitude = np.array([record[1] for record in group])
    longitude = np.array([record[2] for record in group])
    by_segment = {record[3]["segment_id"]: i for i, record in enumerate(group)}
    if len(set(identities)) != len(group) or len(by_segment) != len(group):
        raise ValueError(f"Duplicate vessels or segments in snapshot at {timestamp}")
    for split, index, segment, identity in targets:
        own_index = by_segment.get(segment)
        if own_index is None:
            continue
        lat0, lon0 = latitude[own_index], longitude[own_index]
        x = (
            (np.radians(longitude) - math.radians(lon0))
            * math.cos(math.radians(lat0))
            * 6371000.0
        )
        y = (np.radians(latitude) - math.radians(lat0)) * 6371000.0
        distances = np.sqrt(x * x + y * y)
        candidates = np.flatnonzero((identities != identity) & (distances <= 3000.0))
        order = sorted(candidates, key=lambda i: (distances[i], identities[i]))[:10]
        own_velocity, own_valid = ais_velocity(group[own_index][3], lat0, lat0)
        own_flags = flags[(segment, timestamp)]
        for slot, i in enumerate(order):
            record = group[i][3]
            position = np.array((x[i], y[i]))
            velocity, valid = ais_velocity(record, latitude[i], lat0)
            relative = velocity - own_velocity if own_valid and valid else np.zeros(2)
            speed_sq = float(relative @ relative)
            cpa_valid = own_valid and valid and speed_sq > 1e-8
            tcpa = -float(position @ relative) / speed_sq if cpa_valid else 0.0
            cpa = (
                float(np.linalg.norm(position + tcpa * relative)) if cpa_valid else 0.0
            )
            report_time = record.get("original_report_timestamp_utc") or record.get(
                "source_report_timestamp_utc"
            )
            age = timestamp - epoch(report_time) if report_time else 0
            neighbor_flags = flags.get((record["segment_id"], timestamp), (False,) * 4)
            features[split][index, slot] = (
                *list(position / 3000),
                *list(relative / 5),
                distances[i] / 3000,
                cpa / 3000,
                math.asinh(tcpa / 600),
                math.sqrt(speed_sq) / 10,
                *list(velocity / 5),
                1,
                valid,
                own_valid,
                cpa_valid,
                0,
                1,
                age / 600,
                bool(report_time),
                *neighbor_flags,
                *own_flags,
            )
            masks[split][index, slot] = valid and age >= 0


def prepare(track_root, context_root, output):
    snapshots = sorted(
        (context_root / "social" / "_snapshot_buckets").glob("snapshots-*.csv.gz")
    )
    if len(snapshots) != 128:
        raise ValueError(
            f"Expected 128 EnvShip snapshot buckets, found {len(snapshots)} in {context_root}"
        )
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose a new or empty output directory: {output}")
    targets, flags, ids = defaultdict(list), {}, {}
    features, masks = {}, {}
    for split in ("train", "val", "test"):
        ids[split] = []
        for i, row in enumerate(rows(track_root, split)):
            timestamp = epoch(row["hist_end_ts"])
            segment = row["segment_id"]
            targets[timestamp].append((split, i, segment, int(row["mmsi"])))
            ids[split].append(row["sample_id"])
            current = endpoint_flags(row)
            if flags.setdefault((segment, timestamp), current) != current:
                raise ValueError(
                    f"Inconsistent endpoint flags for {segment} at {timestamp}"
                )
        features[split] = np.zeros(
            (len(ids[split]), 10, len(FEATURE_NAMES)), dtype=np.float32
        )
        masks[split] = np.zeros((len(ids[split]), 10), dtype=bool)
    seen = set()
    for i, path in enumerate(snapshots, 1):
        for timestamp, group in snapshot_rows(path, targets).items():
            if timestamp in seen:
                raise ValueError(
                    f"Snapshot timestamp appears in multiple buckets: {timestamp}"
                )
            populate(group, targets[timestamp], features, masks, flags, timestamp)
            seen.add(timestamp)
        if i % 16 == 0:
            print(f"Processed {i}/{len(snapshots)} snapshot buckets", flush=True)
    for split in ids:
        folder = output / split
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            folder / "neighbors.npz",
            sample_id=np.asarray(ids[split]),
            features=features[split],
            mask=masks[split],
        )
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "feature_names": FEATURE_NAMES,
                "samples": {split: len(values) for split, values in ids.items()},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track-root", type=Path, required=True)
    parser.add_argument("--context-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(
        args.track_root,
        args.context_root or args.track_root / "context_v1",
        args.output,
    )


if __name__ == "__main__":
    main()
