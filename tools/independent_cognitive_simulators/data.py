"""Whitelist-based, row-sliced access to the frozen training and valid data."""

from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


DATA_FILES = {
    "original_steps.npz": frozenset(
        {"tags", "questions", "responses", "timestamps", "source_rows", "offsets", "cut_steps"}
    ),
    "task.npz": frozenset({"uid", "anchors", "episode_id"}),
    "sequences.npz": frozenset({"offsets", "source_rows", "step_questions"}),
    "results.npz": frozenset(
        {
            "uids",
            "pool",
            "all_three_seeds__control_P_G_content_Top20",
            "all_three_seeds__original_D_G_Q_Top20",
            "all_three_seeds__original_D_G_content_Top20",
            "all_three_seeds__control_P_G_Q_Top20",
            "all_three_seeds__control_P_G_content_coarse_Top20",
        }
    ),
}


@dataclass(frozen=True)
class Trajectory:
    uid: int
    q: np.ndarray
    tags: np.ndarray
    y: np.ndarray
    cut: int
    episode: np.ndarray
    anchor: np.ndarray
    source: np.ndarray
    step: np.ndarray | None = None


def _array_header(archive: zipfile.ZipFile, field: str):
    member = f"{field}.npy"
    try:
        stream = archive.open(member, "r")
    except KeyError as error:
        raise ValueError(f"Missing whitelisted array {member}") from error
    with stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version in ((2, 0), (3, 0)):
            shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError(f"Unsupported NPY format {version} in {member}")
        data_offset = stream.tell()
    if dtype.hasobject:
        raise ValueError(f"Object arrays are forbidden: {member}")
    if fortran_order:
        raise ValueError(f"Fortran-ordered arrays are unsupported: {member}")
    return shape, dtype, data_offset


def _allowed_fields(source: Path) -> frozenset[str]:
    fields = DATA_FILES.get(source.name)
    if fields is None:
        raise ValueError(f"NPZ source is not on the data whitelist: {source.name}")
    return fields


def _normalize_ranges(allowed_ranges: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    ranges = []
    for value in allowed_ranges:
        if not isinstance(value, (tuple, list)) or len(value) != 2:
            raise ValueError("Each allowed range must be a (start, stop) pair")
        start, stop = value
        if isinstance(start, (bool, np.bool_)) or isinstance(stop, (bool, np.bool_)):
            raise ValueError("Row offsets must be integers, not booleans")
        if not isinstance(start, (int, np.integer)) or not isinstance(stop, (int, np.integer)):
            raise ValueError("Row offsets must be integers")
        start, stop = int(start), int(stop)
        if start < 0 or stop < start:
            raise ValueError(f"Invalid row range {(start, stop)}")
        ranges.append((start, stop))
    ordered = sorted(ranges)
    for (_, previous_stop), (start, _) in zip(ordered, ordered[1:]):
        if start < previous_stop:
            raise ValueError("Allowed row ranges must not overlap")
    return ranges


def _array_shape(source: str | Path, field: str) -> tuple[int, ...]:
    path = Path(source)
    if field not in _allowed_fields(path):
        raise ValueError(f"Field is not whitelisted for {path.name}: {field}")
    with zipfile.ZipFile(path, "r") as archive:
        shape, _, _ = _array_header(archive, field)
    return tuple(int(value) for value in shape)


def read_rows(
    source: str | Path,
    allowed_ranges: Iterable[tuple[int, int]],
    fields: Iterable[str],
) -> dict[str, np.ndarray]:
    """Read only requested row slices from whitelisted arrays inside an NPZ.

    Results preserve the caller's range order. Array payloads outside these ranges
    are never returned or materialized as NumPy arrays.
    """

    path = Path(source)
    field_whitelist = _allowed_fields(path)
    if isinstance(fields, str):
        raise ValueError("fields must be an iterable of field names, not a string")
    requested_fields = tuple(fields)
    if not requested_fields or len(set(requested_fields)) != len(requested_fields):
        raise ValueError("fields must be a non-empty sequence without duplicates")
    unknown = set(requested_fields) - field_whitelist
    if unknown:
        raise ValueError(f"Fields are not whitelisted for {path.name}: {sorted(unknown)}")
    ranges = _normalize_ranges(allowed_ranges)

    result = {}
    with zipfile.ZipFile(path, "r") as archive:
        for field in requested_fields:
            shape, dtype, data_offset = _array_header(archive, field)
            if not shape:
                raise ValueError(f"Expected row-oriented array: {field}")
            for start, stop in ranges:
                if stop > shape[0]:
                    raise ValueError(
                        f"Row range {(start, stop)} exceeds {field} length {shape[0]}"
                    )

            row_bytes = dtype.itemsize * int(np.prod(shape[1:], dtype=np.int64))
            chunks: dict[int, np.ndarray] = {}
            ordered_ranges = sorted(enumerate(ranges), key=lambda item: item[1][0])
            with archive.open(f"{field}.npy", "r") as stream:
                for range_index, (start, stop) in ordered_ranges:
                    stream.seek(data_offset + start * row_bytes)
                    byte_count = (stop - start) * row_bytes
                    payload = stream.read(byte_count)
                    if len(payload) != byte_count:
                        raise OSError(f"Short read for {field} rows {(start, stop)}")
                    chunk = np.frombuffer(payload, dtype=dtype).copy()
                    chunks[range_index] = chunk.reshape((stop - start, *shape[1:]))

            if ranges:
                result[field] = np.concatenate([chunks[i] for i in range(len(ranges))], axis=0)
            else:
                result[field] = np.empty((0, *shape[1:]), dtype=dtype)
    return result


def _indices_to_ranges(indices: Iterable[int]) -> list[tuple[int, int]]:
    values = sorted(set(int(value) for value in indices))
    if not values:
        return []
    ranges = []
    start = previous = values[0]
    for value in values[1:]:
        if value == previous + 1:
            previous = value
            continue
        ranges.append((start, previous + 1))
        start = previous = value
    ranges.append((start, previous + 1))
    return ranges


def _read_split(root: Path) -> tuple[list[int], list[int]]:
    path = root / "runs" / "pkc_step_set_20261029" / "student_split.json"
    split = json.loads(path.read_text(encoding="utf-8"))
    train = [int(uid) for uid in split["train"]]
    valid = [int(uid) for uid in split["valid"]]
    if len(train) != len(set(train)) or len(valid) != len(set(valid)):
        raise ValueError("Train and valid UID rosters must be unique")
    if set(train) & set(valid):
        raise ValueError("Train and valid UID rosters overlap")
    if any(uid < 0 or uid >= 574 for uid in train + valid):
        raise ValueError("Train or valid UID is outside the frozen roster")
    return train, valid


def _legacy_step_ids(root, io_specs, expected_source):
    """Recreate the legacy raw-step collapse from whitelisted PyKT event rows."""
    path=root/'runs/pykt_feature_pilot_20261024/sequences.npz'
    positions=sorted({k for uid,*_ in io_specs for k in (uid,uid+1)})
    offsets=read_rows(path,_indices_to_ranges(positions),('offsets',))['offsets']
    lookup=dict(zip(positions,map(int,offsets)))
    event_ranges=[(lookup[uid],lookup[uid+1]) for uid,*_ in io_specs]
    event=read_rows(path,event_ranges,('source_rows','step_questions'))
    source=event['source_rows']
    steps=event['step_questions']
    starts=np.r_[0,np.flatnonzero(source[1:]!=source[:-1])+1]
    if (not np.array_equal(source[starts],expected_source)
            or np.any((source[1:]==source[:-1])&(steps[1:]!=steps[:-1]))):
        raise ValueError('PyKT event rows do not reproduce legacy step identities')
    return steps[starts]


def _read_trajectory_roster(
    root: Path,
    uids: list[int],
    *,
    valid: bool,
    include_suffix: bool,
) -> list[Trajectory]:
    original_path = root / "runs" / "cogeer_cms_fpkc_20261102" / "original_steps.npz"
    task_path = (
        root
        / "archive"
        / "runs_explorations"
        / "challenge_metric_20261027"
        / "task.npz"
    )

    offset_positions = sorted({position for uid in uids for position in (uid, uid + 1)})
    cut_positions = sorted(set(uids))
    offset_ranges = _indices_to_ranges(offset_positions)
    cut_ranges = _indices_to_ranges(cut_positions)
    offset_slices = read_rows(original_path, offset_ranges, ("offsets",))["offsets"]
    cut_slices = read_rows(original_path, cut_ranges, ("cut_steps",))["cut_steps"]
    offset_lookup = dict(zip(offset_positions, map(int, offset_slices)))
    cut_lookup = dict(zip(cut_positions, map(int, cut_slices)))

    row_specs = []
    for uid in uids:
        start = offset_lookup[uid]
        full_stop = offset_lookup[uid + 1]
        prefix_stop = start + cut_lookup[uid]
        if not start <= prefix_stop <= full_stop:
            raise ValueError(f"Invalid cutoff for UID {uid}")
        stop = full_stop if (not valid or include_suffix) else prefix_stop
        row_specs.append((uid, start, stop, cut_lookup[uid]))

    # Source rows are grouped by UID in the frozen files. Sort only for I/O;
    # reconstruct the public roster in the split JSON's original order below.
    io_specs = sorted(row_specs, key=lambda spec: spec[1])
    ranges = [(start, stop) for _, start, stop, _ in io_specs]
    original_fields = read_rows(
        original_path,
        ranges,
        ("questions", "tags", "responses", "source_rows"),
    )
    task_fields = read_rows(task_path, ranges, ("uid", "episode_id", "anchors"))

    step_fields = None
    if valid and include_suffix:
        step_fields = _legacy_step_ids(root,io_specs,original_fields["source_rows"])

    blocks = {}
    cursor = 0
    for io_index, (uid, start, stop, cut) in enumerate(io_specs):
        length = stop - start
        block = slice(cursor, cursor + length)
        blocks[uid] = {
            "questions": original_fields["questions"][block],
            "tags": original_fields["tags"][block],
            "responses": original_fields["responses"][block],
            "source_rows": original_fields["source_rows"][block],
            "uid": task_fields["uid"][block],
            "episode_id": task_fields["episode_id"][block],
            "anchors": task_fields["anchors"][block],
            "step": None if step_fields is None else step_fields[block],
            "cut": cut,
            "source_start": start,
        }
        cursor += length

    trajectories = []
    for uid in uids:
        block = blocks[uid]
        q = np.asarray(block["questions"], dtype=np.int64)
        tags = np.asarray(block["tags"], dtype=np.uint8)
        y = np.asarray(block["responses"], dtype=np.uint8)
        episode = np.asarray(block["episode_id"], dtype=np.int64)
        source = np.asarray(block["source_rows"], dtype=np.int64)
        anchor = np.asarray(block["anchors"], dtype=np.int64) - int(block["source_start"])
        expected_length = len(q)
        if not np.all(np.asarray(block["uid"]) == uid):
            raise ValueError(f"Task UID rows are misaligned for UID {uid}")
        if tags.shape != (expected_length, 112) or y.shape != (expected_length,):
            raise ValueError(f"Invalid step-array shapes for UID {uid}")
        if np.any((tags != 0) & (tags != 1)) or np.any((y != 0) & (y != 1)):
            raise ValueError(f"Non-binary tags or responses for UID {uid}")
        if np.any(anchor < 0) or np.any(anchor > np.arange(expected_length)):
            raise ValueError(f"Invalid episode anchor for UID {uid}")
        if expected_length:
            first_by_episode = {}
            for row, episode_id in enumerate(episode):
                first_by_episode.setdefault(int(episode_id), row)
            expected_anchor = np.fromiter(
                (first_by_episode[int(episode_id)] for episode_id in episode),
                dtype=np.int64,
                count=expected_length,
            )
            if not np.array_equal(anchor, expected_anchor):
                raise ValueError(f"Episode anchors do not point to first rows for UID {uid}")
        cut = block["cut"] if (not valid or include_suffix) else expected_length
        step = None if block["step"] is None else np.asarray(block["step"], dtype=np.int64)
        trajectories.append(
            Trajectory(
                uid=uid,
                q=q,
                tags=tags,
                y=y,
                cut=int(cut),
                episode=episode,
                anchor=anchor,
                source=source,
                step=step,
            )
        )
    return trajectories


def load_train(root: str | Path) -> list[Trajectory]:
    """Load only full trajectories belonging to the frozen training roster."""

    root = Path(root)
    train_uids, _ = _read_split(root)
    return _read_trajectory_roster(
        root, train_uids, valid=False, include_suffix=True
    )


def load_valid(root: str | Path, *, include_suffix: bool = False) -> list[Trajectory]:
    """Load valid prefixes; full valid trajectories require explicit authorization."""

    if not isinstance(include_suffix, bool):
        raise TypeError("include_suffix must be an explicit bool")
    root = Path(root)
    _, valid_uids = _read_split(root)
    return _read_trajectory_roster(
        root, valid_uids, valid=True, include_suffix=include_suffix
    )
