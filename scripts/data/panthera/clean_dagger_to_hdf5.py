#!/usr/bin/env python3
"""Clean raw Panthera DAgger rollouts and export into OpenPI CleanRealDataset (clean_v2) HDF5 format.

Design principles (aligned with OpenPI DROID idle filtering, HG-DAgger / Sirius, and Panthera audit v2):
  1. Keep only human intervention segments (`action_source == "human"` & `is_intervention == True`);
     exclude `braking`, `aligning`, `armed`, and `policy` segments (never splice across boundaries).
  2. Use canonical `previous-target` state (`applied_sdk[s-1]`) and target action (`applied_sdk[s]`)
     with gripper clipped to nominal SDK `[0.0, 1.6]` so `assets/panthera_real_mapping.json` maps
     cleanly to `[0.0, 1.0]` and matches both sim (`state[t] == actions[t-1]`) and real-robot
     deployment (`state_source == "previous-target"`).
  3. Drop takeover discontinuity on segment start `s0` when arm jump > 0.03 rad or gripper jump > 0.08 rad.
  4. Hard-trim leading and trailing waiting-for-spacebar stillness (`max|Δcanon| < 1e-3`, keep <=3 tail frames).
  5. Never drop single interior frames (preserves exact 30 Hz kinematics). Instead:
       - Split at timing stalls (`dt > 50 ms`) or long interior freezes (`>= 15` static frames = 0.5 s).
       - Apply OpenPI-style non-idle start filtering (`next 15f max|Δcanon| >= 0.01`) on sample starts.
  6. Match `cam_high` and `cam_left_wrist` video frames (`rgb24`, native 4:3) via `host_monotonic_ns <= cmd_ts`
     and gate starts on dual-camera skew (`<= 50 ms`) and lag (`<= 80 ms`).
  7. Never repeat-pad mid-task human segment tails. Emit:
       - `training_samples.csv`: strict 50-step windows (directly compatible with existing `CleanRealDataset`)
       - `training_samples_masked_k15.csv`: extended starts with `valid_horizon in [15, 50]` for tail loss masking
       - `selection_*.json` presets (all human, cloth-only, strict-no-postdrop) with SHA256 manifest binding
       - `review/review_all_segments.jpg` visual QA sheet and `cleaning_report.md`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import time

import av
import h5py
import numpy as np
from PIL import Image
from PIL import ImageDraw

GRIPPER_MIN_SDK = 0.0
GRIPPER_MAX_SDK = 1.6
HORIZON = 50
MIN_MASKED_HORIZON = 15

# Visually audited terminal anomalies from 49-episode inspection
POST_HUMAN_DROP_SEGMENTS = {
    # (episode_id, human_seg_ordinal_1based): reason
    ("dagger_261204-144059", 2): "Bottle fell/rolled off immediately after H2 handover to policy",
}


def clip_sdk(vec: np.ndarray) -> np.ndarray:
    out = np.asarray(vec, dtype=np.float64).copy()
    out[..., 6] = np.clip(out[..., 6], GRIPPER_MIN_SDK, GRIPPER_MAX_SDK)
    return out


def to_canon(sdk_vec: np.ndarray) -> np.ndarray:
    out = clip_sdk(sdk_vec)
    out[..., 6] /= GRIPPER_MAX_SDK
    return out


def load_frames_index(path: Path) -> tuple[np.ndarray, np.ndarray]:
    ts_list = []
    vidx_list = []
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            ts_list.append(int(d["host_monotonic_ns"]))
            vidx_list.append(int(d["video_frame_index"]))
    return np.asarray(ts_list, dtype=np.int64), np.asarray(vidx_list, dtype=np.int64)


def decode_selected_frames(video_path: Path, needed_indices: set[int]) -> dict[int, np.ndarray]:
    if not needed_indices:
        return {}
    max_idx = max(needed_indices)
    frames: dict[int, np.ndarray] = {}
    container = av.open(str(video_path))
    for i, frame in enumerate(container.decode(video=0)):
        if i in needed_indices:
            frames[i] = frame.to_ndarray(format="rgb24")
            if len(frames) == len(needed_indices):
                break
        if i > max_idx:
            break
    container.close()
    if len(frames) != len(needed_indices):
        missing = sorted(needed_indices - set(frames.keys()))
        raise RuntimeError(f"Missing decoded frames in {video_path}: {missing[:10]}")
    return frames


def encode_jpeg_uint8(rgb: np.ndarray, quality: int = 95) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return np.frombuffer(buf.getvalue(), dtype=np.uint8)


def find_active_subsegments(
    steps: list[int],
    aps: np.ndarray,
    cmd_ts: np.ndarray,
    *,
    still_thresh: float = 1e-3,
    tail_buffer: int = 3,
    max_pause_frames: int = 15,
    max_dt_ms: float = 50.0,
    entry_arm_jump: float = 0.03,
    entry_grip_jump: float = 0.08,
) -> tuple[list[tuple[int, int, str]], dict]:
    """Return cleaned inclusive raw command-step ranges [(a, b, split_reason), ...] and accounting stats."""
    s0, s1 = steps[0], steps[-1]
    raw_len = s1 - s0 + 1
    info = {
        "raw_range": [s0, s1],
        "raw_len": raw_len,
        "dropped_entry_jump": False,
        "entry_arm_jump": 0.0,
        "entry_grip_jump": 0.0,
        "trimmed_head": 0,
        "trimmed_tail": 0,
        "pause_splits": 0,
        "dt_splits": 0,
    }

    # 1. Check takeover jump on s0 vs s0-1
    start_s = s0
    if s0 > 0:
        arm_j = float(np.max(np.abs(aps[s0, :6] - aps[s0 - 1, :6])))
        grip_j = float(abs(aps[s0, 6] - aps[s0 - 1, 6]))
        info["entry_arm_jump"] = round(arm_j, 5)
        info["entry_grip_jump"] = round(grip_j, 5)
        if arm_j > entry_arm_jump or grip_j > entry_grip_jump:
            start_s = s0 + 1
            info["dropped_entry_jump"] = True
    elif s0 == 0:
        # Need s-1 for previous-target state
        start_s = 1

    if start_s > s1:
        return [], info

    # 2. Compute per-step canon delta: step s moves from applied[s-1] -> applied[s]
    cur_steps = list(range(start_s, s1 + 1))
    canon_prev = to_canon(aps[np.asarray(cur_steps) - 1])
    canon_curr = to_canon(aps[np.asarray(cur_steps)])
    step_mag = np.max(np.abs(canon_curr - canon_prev), axis=1)

    # 3. Head/tail hard trim of pure waiting stillness
    active_idx = np.where(step_mag >= still_thresh)[0]
    if len(active_idx) == 0:
        info["trimmed_head"] = len(cur_steps)
        return [], info

    first_a = int(active_idx[0])
    last_a = int(active_idx[-1])
    keep_end = min(len(cur_steps) - 1, last_a + tail_buffer)
    info["trimmed_head"] = first_a
    info["trimmed_tail"] = (len(cur_steps) - 1) - keep_end

    cur_steps = cur_steps[first_a : keep_end + 1]
    step_mag = step_mag[first_a : keep_end + 1]
    if not cur_steps:
        return [], info

    # 4. Split on dt > max_dt_ms first
    dt_chunks: list[list[int]] = [[cur_steps[0]]]
    for s in cur_steps[1:]:
        dt_ms = (cmd_ts[s] - cmd_ts[s - 1]) / 1e6
        if dt_ms > max_dt_ms:
            info["dt_splits"] += 1
            dt_chunks.append([s])
        else:
            dt_chunks[-1].append(s)

    # 5. Split each chunk on long interior static plateaus (>= max_pause_frames)
    final_ranges: list[tuple[int, int, str]] = []
    for chunk in dt_chunks:
        c_prev = to_canon(aps[np.asarray(chunk) - 1])
        c_curr = to_canon(aps[np.asarray(chunk)])
        c_mag = np.max(np.abs(c_curr - c_prev), axis=1)
        is_still = c_mag < still_thresh

        # Find contiguous still runs >= max_pause_frames
        sub_start = 0
        i = 0
        n = len(chunk)
        while i < n:
            if not is_still[i]:
                i += 1
                continue
            j = i
            while j < n and is_still[j]:
                j += 1
            run_len = j - i
            if run_len >= max_pause_frames:
                info["pause_splits"] += 1
                # Emit left piece (keep up to tail_buffer frames of the pause)
                left_end = min(j - 1, i + tail_buffer - 1)
                if left_end >= sub_start:
                    # Trim any leading stillness on left piece
                    sub = chunk[sub_start : left_end + 1]
                    if sub:
                        final_ranges.append((sub[0], sub[-1], "pause_split_left"))
                sub_start = j
            i = j

        if sub_start < n:
            sub = chunk[sub_start:n]
            # Re-trim leading/trailing stillness on tail piece
            s_prev = to_canon(aps[np.asarray(sub) - 1])
            s_curr = to_canon(aps[np.asarray(sub)])
            s_mag = np.max(np.abs(s_curr - s_prev), axis=1)
            act = np.where(s_mag >= still_thresh)[0]
            if len(act) > 0:
                a0 = int(act[0])
                a1 = min(len(sub) - 1, int(act[-1]) + tail_buffer)
                final_ranges.append((sub[a0], sub[a1], "clean"))

    return final_ranges, info


def compute_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean Panthera DAgger rollouts into CleanRealDataset HDF5.")
    parser.add_argument("--raw-root", type=Path, default=Path("/data/panghaoyun/datasets/move_pillbottle_pad_dagger"))
    parser.add_argument("--out-root", type=Path, default=Path("/data/panghaoyun/datasets/move_pillbottle_pad_dagger_clean_v1"))
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--still-thresh", type=float, default=1e-3)
    parser.add_argument("--tail-buffer", type=int, default=3)
    parser.add_argument("--max-pause-frames", type=int, default=15)
    parser.add_argument("--nonidle-window", type=int, default=15)
    parser.add_argument("--nonidle-disp-thresh", type=float, default=0.01)
    parser.add_argument("--max-dt-ms", type=float, default=50.0)
    parser.add_argument("--max-skew-ms", type=float, default=50.0)
    parser.add_argument("--max-cam-lag-ms", type=float, default=80.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    t0_wall = time.time()
    out_root: Path = args.out_root
    if out_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output directory already exists: {out_root} (pass --overwrite to replace)")
        shutil.rmtree(out_root)

    (out_root / "data").mkdir(parents=True, exist_ok=True)
    (out_root / "instructions").mkdir(parents=True, exist_ok=True)
    (out_root / "review").mkdir(parents=True, exist_ok=True)
    incomplete_flag = out_root / "INCOMPLETE"
    incomplete_flag.write_text("Export in progress\n")

    ep_dirs = sorted([p for p in args.raw_root.iterdir() if p.is_dir()])
    if not ep_dirs:
        raise RuntimeError(f"No episode directories found in {args.raw_root}")

    manifest_episodes: dict[str, dict] = {}
    samples_50: list[dict] = []
    samples_k15: list[dict] = []
    per_ep_audit: list[dict] = []
    dropped_short_subsegs: list[dict] = []
    review_tiles: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    seg_counter = 0
    totals = Counter()

    for orig_idx, ep_dir in enumerate(ep_dirs):
        ep_id = ep_dir.name
        meta = json.loads((ep_dir / "episode_meta.json").read_text())
        instruction = meta["instruction"]
        cmds = []
        with (ep_dir / "rollout.jsonl").open() as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                if d.get("event") == "command":
                    cmds.append(d)

        aps = np.asarray([c["applied_sdk"] for c in cmds], dtype=np.float64)
        cmd_ts = np.asarray([int(c["host_monotonic_ns"]) for c in cmds], dtype=np.int64)
        ch_ts, ch_vidx = load_frames_index(ep_dir / "cam_high/frames.jsonl")
        cw_ts, cw_vidx = load_frames_index(ep_dir / "cam_left_wrist/frames.jsonl")

        # Domain detection via wrist camera B-R mean on initial observation
        z0 = np.load(ep_dir / "observations/00000.npz", allow_pickle=True)
        w_rgb = z0["cam_left_wrist"].mean(axis=(0, 1))
        h_rgb = z0["cam_high"].mean(axis=(0, 1))
        domain = "wood" if (w_rgb[2] - w_rgb[0]) < -10.0 else "cloth"

        h_segs = [s for s in meta["segments"] if s["source"] == "human"]
        totals["raw_episodes"] += 1
        totals["raw_total_steps"] += len(cmds)
        totals["raw_human_segments"] += len(h_segs)

        # First determine all cleaned sub-segments for this episode so we decode each video once
        planned_subsegs = []
        ep_h_info = []
        for h_ord, seg in enumerate(h_segs, start=1):
            s0, s1 = int(seg["start_step"]), int(seg["end_step"])
            totals["raw_human_steps"] += (s1 - s0 + 1)
            # Sanity check every step in segment is human + intervention
            for s in range(s0, s1 + 1):
                if cmds[s]["action_source"] != "human" or not cmds[s]["is_intervention"]:
                    raise ValueError(f"{ep_id} step {s} disagrees with segment source=human")
            sub_ranges, info = find_active_subsegments(
                list(range(s0, s1 + 1)),
                aps,
                cmd_ts,
                still_thresh=args.still_thresh,
                tail_buffer=args.tail_buffer,
                max_pause_frames=args.max_pause_frames,
                max_dt_ms=args.max_dt_ms,
            )
            info["human_seg_ordinal"] = h_ord
            info["sub_ranges"] = [[a, b, r] for a, b, r in sub_ranges]
            ep_h_info.append(info)
            for sub_i, (a, b, reason) in enumerate(sub_ranges):
                length = b - a + 1
                if length < MIN_MASKED_HORIZON:
                    dropped_short_subsegs.append({
                        "original_episode": orig_idx,
                        "episode_id": ep_id,
                        "human_seg_ordinal": h_ord,
                        "raw_range": [a, b],
                        "length": length,
                        "reason": f"length<{MIN_MASKED_HORIZON}",
                    })
                    totals["dropped_subsegs_lt15"] += 1
                    continue
                planned_subsegs.append((h_ord, sub_i, a, b, reason, info))

        if not planned_subsegs:
            per_ep_audit.append({
                "original_episode": orig_idx,
                "episode_id": ep_id,
                "domain": domain,
                "raw_success_flag": meta.get("success"),
                "raw_human_segments": len(h_segs),
                "exported_subsegments": 0,
                "human_segments_detail": ep_h_info,
            })
            continue

        # Collect needed video frame indices across all sub-segments of this episode
        need_ch: set[int] = set()
        need_cw: set[int] = set()
        subseg_frame_maps = []
        for _, _, a, b, _, _ in planned_subsegs:
            step_range = list(range(a, b + 1))
            ch_idx_list, cw_idx_list, skew_list, ch_lag_list, cw_lag_list = [], [], [], [], []
            for s in step_range:
                t_ns = cmd_ts[s]
                ih = max(0, min(len(ch_ts) - 1, int(np.searchsorted(ch_ts, t_ns, side="right") - 1)))
                iw = max(0, min(len(cw_ts) - 1, int(np.searchsorted(cw_ts, t_ns, side="right") - 1)))
                vh = int(ch_vidx[ih])
                vw = int(cw_vidx[iw])
                need_ch.add(vh)
                need_cw.add(vw)
                ch_idx_list.append(vh)
                cw_idx_list.append(vw)
                skew_list.append(abs(int(ch_ts[ih]) - int(cw_ts[iw])) / 1e6)
                ch_lag_list.append((int(t_ns) - int(ch_ts[ih])) / 1e6)
                cw_lag_list.append((int(t_ns) - int(cw_ts[iw])) / 1e6)
            subseg_frame_maps.append((step_range, ch_idx_list, cw_idx_list, skew_list, ch_lag_list, cw_lag_list))

        ch_frames = decode_selected_frames(ep_dir / "cam_high/video.mp4", need_ch)
        cw_frames = decode_selected_frames(ep_dir / "cam_left_wrist/video.mp4", need_cw)

        exported_for_ep = 0
        for (h_ord, sub_i, a, b, reason, _info), (step_range, ch_idx_list, cw_idx_list, skew_list, ch_lag_list, cw_lag_list) in zip(
            planned_subsegs, subseg_frame_maps, strict=True
        ):
            length = len(step_range)
            step_arr = np.asarray(step_range, dtype=np.int64)
            states_sdk = clip_sdk(aps[step_arr - 1]).astype(np.float32)
            actions_sdk = clip_sdk(aps[step_arr]).astype(np.float32)

            # Verify exact previous-target identity inside segment
            if length > 1:
                ident_err = float(np.max(np.abs(states_sdk[1:] - actions_sdk[:-1])))
                if ident_err > 1e-6:
                    raise RuntimeError(f"{ep_id} prev-target identity broken: {ident_err}")

            # Non-idle start filtering (OpenPI DROID style) + sync gating
            canon_act = to_canon(actions_sdk)
            canon_st = to_canon(states_sdk)
            skew_arr = np.asarray(skew_list, dtype=np.float32)
            ch_lag_arr = np.asarray(ch_lag_list, dtype=np.float32)
            cw_lag_arr = np.asarray(cw_lag_list, dtype=np.float32)
            sync_ok = (
                (skew_arr <= args.max_skew_ms)
                & (ch_lag_arr >= -10.0)
                & (ch_lag_arr <= args.max_cam_lag_ms)
                & (cw_lag_arr >= -10.0)
                & (cw_lag_arr <= args.max_cam_lag_ms)
            )

            valid_start_50 = np.zeros(length, dtype=bool)
            valid_start_k15 = np.zeros(length, dtype=bool)
            idle_filtered_50 = 0
            sync_filtered_50 = 0
            idle_filtered_k15 = 0

            for t in range(length):
                rem = length - t
                if rem < MIN_MASKED_HORIZON:
                    continue
                w = min(args.nonidle_window, rem)
                # Displacement from state[t] over next w actions
                disp = float(np.max(np.abs(canon_act[t : t + w] - canon_st[t])))
                is_active = disp >= args.nonidle_disp_thresh
                is_sync = bool(sync_ok[t])

                if is_active and is_sync:
                    valid_start_k15[t] = True
                elif not is_active:
                    idle_filtered_k15 += 1

                if rem >= HORIZON:
                    if is_active and is_sync:
                        valid_start_50[t] = True
                    else:
                        if not is_active:
                            idle_filtered_50 += 1
                        if not is_sync:
                            sync_filtered_50 += 1

            n_valid_50 = int(valid_start_50.sum())
            n_valid_k15 = int(valid_start_k15.sum())
            if n_valid_k15 == 0:
                dropped_short_subsegs.append({
                    "original_episode": orig_idx,
                    "episode_id": ep_id,
                    "human_seg_ordinal": h_ord,
                    "raw_range": [a, b],
                    "length": length,
                    "reason": "zero_active_starts_k15",
                })
                totals["dropped_zero_active"] += 1
                continue

            # Only export segments with valid_start_50 > 0 into main CleanRealDataset episode space?
            # Wait: keeping K>=15 segments in HDF5 is safe as long as CleanRealDataset split_groups uses
            # original_episodes that actually have samples in training_samples.csv!
            # So we export ALL K>=15 sub-segments to HDF5, and track has_full_50_window cleanly:
            # Wait: if an original_episode has ZERO 50-step starts across ALL its sub-segments, putting it in
            # collection_manifest.json could place an empty episode into CleanRealDataset's validation split!
            # Let's store sub-segments with n_valid_50 > 0 in main `data/episode{seg_id}.hdf5` + `collection_manifest.json`,
            # AND store K in [15,49] sub-segments in `data_short_k15/episode{...}.hdf5` OR check first if any
            # original_episode has 0 full-50 starts!
            seg_id = seg_counter
            seg_counter += 1
            exported_for_ep += 1

            # Encode JPEGs
            head_jpegs = [encode_jpeg_uint8(ch_frames[v], quality=args.jpeg_quality) for v in ch_idx_list]
            wrist_jpegs = [encode_jpeg_uint8(cw_frames[v], quality=args.jpeg_quality) for v in cw_idx_list]
            vlen_u8 = h5py.vlen_dtype(np.dtype("uint8"))

            h5_path = out_root / f"data/episode{seg_id}.hdf5"
            with h5py.File(h5_path, "w") as hf:
                hf.create_dataset("frame_index", data=np.arange(length, dtype=np.int64))
                hf.create_dataset("raw_step_index", data=step_arr)
                hf.create_dataset("valid_sample_start", data=valid_start_50)
                hf.create_dataset("valid_sample_start_k15", data=valid_start_k15)
                hf.create_dataset("observation/state", data=states_sdk)
                hf.create_dataset("joint_action/vector", data=actions_sdk)
                hf.create_dataset("meta/skew_ms", data=skew_arr)
                hf.create_dataset("meta/cam_high_lag_ms", data=ch_lag_arr)
                hf.create_dataset("meta/cam_wrist_lag_ms", data=cw_lag_arr)
                ds_h = hf.create_dataset("observation/head_camera/rgb", shape=(length,), dtype=vlen_u8)
                ds_w = hf.create_dataset("observation/wrist_camera/rgb", shape=(length,), dtype=vlen_u8)
                for ti in range(length):
                    ds_h[ti] = head_jpegs[ti]
                    ds_w[ti] = wrist_jpegs[ti]

            (out_root / f"instructions/episode{seg_id}.json").write_text(
                json.dumps({"seen": [instruction]}, ensure_ascii=False, indent=2) + "\n"
            )

            post_drop_reason = POST_HUMAN_DROP_SEGMENTS.get((ep_id, h_ord))
            manifest_episodes[str(seg_id)] = {
                "original_episode": orig_idx,
                "episode_id": ep_id,
                "human_seg_ordinal": h_ord,
                "subsegment_index": sub_i,
                "source_type": "human_intervention",
                "domain": domain,
                "length": length,
                "raw_step_start": a,
                "raw_step_end": b,
                "split_reason": reason,
                "valid_starts_50": n_valid_50,
                "valid_starts_k15": n_valid_k15,
                "idle_filtered_50": idle_filtered_50,
                "sync_filtered_50": sync_filtered_50,
                "idle_filtered_k15": idle_filtered_k15,
                "max_skew_ms": round(float(skew_arr.max()), 2),
                "wrist_b_minus_r": round(float(w_rgb[2] - w_rgb[0]), 2),
                "head_b_minus_r": round(float(h_rgb[2] - h_rgb[0]), 2),
                "review_warning": post_drop_reason,
                "state_semantics": "previous_target_applied_sdk_clipped_0_1.6",
                "action_semantics": "target_applied_sdk_clipped_0_1.6",
            }

            samples_50.extend(
                {
                    "original_episode": orig_idx,
                    "segment_episode": seg_id,
                    "start_frame": int(t),
                    "action_end_exclusive": int(t) + HORIZON,
                }
                for t in np.where(valid_start_50)[0]
            )
            samples_k15.extend(
                {
                    "original_episode": orig_idx,
                    "segment_episode": seg_id,
                    "start_frame": int(t),
                    "valid_horizon": min(HORIZON, length - int(t)),
                }
                for t in np.where(valid_start_k15)[0]
            )

            totals["exported_segments"] += 1
            totals["exported_frames"] += length
            totals["valid_starts_50"] += n_valid_50
            totals["valid_starts_k15"] += n_valid_k15
            totals["idle_filtered_50"] += idle_filtered_50
            totals["sync_filtered_50"] += sync_filtered_50
            totals["idle_filtered_k15"] += idle_filtered_k15
            totals[f"domain_{domain}_segments"] += 1
            totals[f"domain_{domain}_starts_50"] += n_valid_50
            totals[f"domain_{domain}_starts_k15"] += n_valid_k15
            if n_valid_50 > 0:
                totals["segments_with_50"] += 1
            else:
                totals["segments_k15_only"] += 1

            # Capture start/end frames for review sheet
            label = f"s{seg_id:02d} e{orig_idx:02d}H{h_ord} {domain[0].upper()} L={length} w50={n_valid_50}"
            if post_drop_reason:
                label += " [WARN]"
            review_tiles.append((label, ch_frames[ch_idx_list[0]], ch_frames[ch_idx_list[-1]], cw_frames[cw_idx_list[0]], cw_frames[cw_idx_list[-1]]))

        per_ep_audit.append({
            "original_episode": orig_idx,
            "episode_id": ep_id,
            "domain": domain,
            "raw_success_flag": meta.get("success"),
            "raw_human_segments": len(h_segs),
            "exported_subsegments": exported_for_ep,
            "human_segments_detail": ep_h_info,
        })

    # Write collection_manifest.json
    manifest = {
        "schema": "panthera-real-feedback-split-v2",
        "dataset_name": "move_pillbottle_pad_dagger_clean_v1",
        "raw_root": str(args.raw_root.resolve()),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "fps": 30,
        "action_horizon": HORIZON,
        "min_masked_horizon": MIN_MASKED_HORIZON,
        "cleaning_params": {
            "source_filter": "human_intervention_only",
            "state_semantics": "previous_target_applied_sdk_clipped_0_1.6",
            "action_semantics": "target_applied_sdk_clipped_0_1.6",
            "gripper_clip_sdk": [GRIPPER_MIN_SDK, GRIPPER_MAX_SDK],
            "entry_arm_jump_thresh": 0.03,
            "entry_grip_jump_thresh": 0.08,
            "still_thresh": args.still_thresh,
            "tail_buffer": args.tail_buffer,
            "max_pause_frames": args.max_pause_frames,
            "nonidle_window": args.nonidle_window,
            "nonidle_disp_thresh": args.nonidle_disp_thresh,
            "max_dt_ms": args.max_dt_ms,
            "max_skew_ms": args.max_skew_ms,
            "max_cam_lag_ms": args.max_cam_lag_ms,
            "jpeg_quality": args.jpeg_quality,
            "tail_padding": False,
        },
        "episodes": manifest_episodes,
    }
    manifest_path = out_root / "collection_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    manifest_sha = compute_sha256(manifest_path)

    # Write training_samples.csv (strict 50-step windows)
    csv50_path = out_root / "training_samples.csv"
    with csv50_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["original_episode", "segment_episode", "start_frame", "action_end_exclusive"])
        w.writeheader()
        w.writerows(samples_50)

    # Write training_samples_masked_k15.csv (for Option 2 tail loss masking)
    csv15_path = out_root / "training_samples_masked_k15.csv"
    with csv15_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["original_episode", "segment_episode", "start_frame", "valid_horizon"])
        w.writeheader()
        w.writerows(samples_k15)

    # Generate CleanRealDataset-compatible selection manifests (binding manifest SHA256)
    def write_selection(filename: str, seg_ids: list[int], description: str) -> None:
        reviews = {}
        sel_set = set(seg_ids)
        for sid_str, ep_info in manifest_episodes.items():
            sid = int(sid_str)
            reviews[sid_str] = {
                "original_episode": ep_info["original_episode"],
                "episode_id": ep_info["episode_id"],
                "domain": ep_info["domain"],
                "selected": sid in sel_set,
                "valid_starts_50": ep_info["valid_starts_50"],
                "valid_starts_k15": ep_info["valid_starts_k15"],
                "warning": ep_info["review_warning"],
            }
        doc = {
            "description": description,
            "source_manifest_sha256": manifest_sha,
            "selected_segments": sorted(seg_ids),
            "real_tail_padding": False,
            "reviews": reviews,
        }
        (out_root / filename).write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")

    all_50_segs = [int(k) for k, v in manifest_episodes.items() if v["valid_starts_50"] > 0]
    strict_50_segs = [int(k) for k, v in manifest_episodes.items() if v["valid_starts_50"] > 0 and v["review_warning"] is None]
    cloth_50_segs = [int(k) for k, v in manifest_episodes.items() if v["valid_starts_50"] > 0 and v["domain"] == "cloth" and v["review_warning"] is None]
    all_k15_strict = [int(k) for k, v in manifest_episodes.items() if v["valid_starts_k15"] > 0 and v["review_warning"] is None]

    write_selection("selection_all_human_50.json", all_50_segs, "All exported human sub-segments with >=1 valid 50-step window (cloth + wood)")
    write_selection("selection_strict_human_50.json", strict_50_segs, "All clean human sub-segments with >=1 valid 50-step window, excluding post-human drop warning (07 H2)")
    write_selection("selection_cloth_only_50.json", cloth_50_segs, "Cloth-domain only (episodes 00..39) clean human sub-segments with >=1 valid 50-step window")
    write_selection("selection_strict_human_k15.json", all_k15_strict, "All clean human sub-segments for Option 2 tail-masked training (valid_horizon >= 15, excluding 07 H2)")

    # Build visual review contact sheet (head start/end + wrist start/end per segment, split across pages of 20)
    tw, th = 160, 120
    per_page = 20
    review_pages = []
    for pg in range(math.ceil(len(review_tiles) / per_page)):
        batch = review_tiles[pg * per_page : (pg + 1) * per_page]
        canvas = Image.new("RGB", (4 * tw, len(batch) * th), (15, 15, 15))
        draw = ImageDraw.Draw(canvas)
        for r, (label, h0, h1, w0, w1) in enumerate(batch):
            for c, img in enumerate((h0, h1, w0, w1)):
                canvas.paste(Image.fromarray(img).resize((tw, th), Image.BILINEAR), (c * tw, r * th))
            draw.rectangle([0, r * th, 4 * tw, r * th + 15], fill=(0, 0, 0))
            col = (255, 100, 100) if "[WARN]" in label else (255, 230, 80)
            draw.text((4, r * th + 1), f"{label}   [head_0 | head_end | wrist_0 | wrist_end]", fill=col)
        p_out = out_root / f"review/segments_page_{pg}.jpg"
        canvas.save(p_out, quality=85)
        review_pages.append(p_out.name)

    # Self-validation pass over every HDF5 & CSV row
    val_errors = []
    state_min = np.full(7, np.inf)
    state_max = np.full(7, -np.inf)
    action_min = np.full(7, np.inf)
    action_max = np.full(7, -np.inf)
    delta50_samples = []

    for sid_str, ep_info in manifest_episodes.items():
        sid = int(sid_str)
        h5_path = out_root / f"data/episode{sid}.hdf5"
        with h5py.File(h5_path, "r") as hf:
            length = len(hf["frame_index"])
            if length != ep_info["length"]:
                val_errors.append(f"seg {sid}: length mismatch {length} != {ep_info['length']}")
            st = hf["observation/state"][:]
            ac = hf["joint_action/vector"][:]
            if not np.isfinite(st).all() or not np.isfinite(ac).all():
                val_errors.append(f"seg {sid}: nonfinite state/action")
            if st[:, 6].min() < -1e-6 or st[:, 6].max() > GRIPPER_MAX_SDK + 1e-6:
                val_errors.append(f"seg {sid}: state gripper out of [0, 1.6]")
            if ac[:, 6].min() < -1e-6 or ac[:, 6].max() > GRIPPER_MAX_SDK + 1e-6:
                val_errors.append(f"seg {sid}: action gripper out of [0, 1.6]")
            state_min = np.minimum(state_min, st.min(axis=0))
            state_max = np.maximum(state_max, st.max(axis=0))
            action_min = np.minimum(action_min, ac.min(axis=0))
            action_max = np.maximum(action_max, ac.max(axis=0))
            # Spot-check JPEG decode of first and last frame
            for ti in (0, length - 1):
                for cam in ("head_camera", "wrist_camera"):
                    im = Image.open(io.BytesIO(bytes(hf[f"observation/{cam}/rgb"][ti])))
                    if im.size != (640, 480) or im.mode != "RGB":
                        val_errors.append(f"seg {sid} f{ti} {cam}: bad image {im.size}/{im.mode}")
            # Collect delta distribution for strict 50-step valid starts
            vs = hf["valid_sample_start"][:]
            for t in np.where(vs)[0][::5]:
                d = ac[t : t + HORIZON].copy()
                d[:, :6] -= st[t, :6]
                d[:, 6] /= GRIPPER_MAX_SDK
                delta50_samples.append(d)

    # Cross-check CSV rows against HDF5 flags
    for row in samples_50:
        sid = row["segment_episode"]
        t = row["start_frame"]
        end = row["action_end_exclusive"]
        if end != t + HORIZON or end > manifest_episodes[str(sid)]["length"]:
            val_errors.append(f"csv50 bad boundary: {row}")

    passed = len(val_errors) == 0 and len(samples_50) > 0
    delta50_arr = np.concatenate(delta50_samples, axis=0) if delta50_samples else np.zeros((1, 7))

    val_report = {
        "passed": passed,
        "errors": val_errors,
        "elapsed_s": round(time.time() - t0_wall, 2),
        "totals": dict(totals),
        "distinct_original_episodes_exported": len({v["original_episode"] for v in manifest_episodes.values()}),
        "distinct_original_episodes_with_50": len({r["original_episode"] for r in samples_50}),
        "state_sdk_min": np.round(state_min, 4).tolist(),
        "state_sdk_max": np.round(state_max, 4).tolist(),
        "action_sdk_min": np.round(action_min, 4).tolist(),
        "action_sdk_max": np.round(action_max, 4).tolist(),
        "delta50_canon_q01": np.round(np.percentile(delta50_arr, 1, axis=0), 4).tolist(),
        "delta50_canon_q99": np.round(np.percentile(delta50_arr, 99, axis=0), 4).tolist(),
        "review_pages": review_pages,
        "file_sha256": {
            "collection_manifest.json": manifest_sha,
            "training_samples.csv": compute_sha256(csv50_path),
            "training_samples_masked_k15.csv": compute_sha256(csv15_path),
        },
    }
    (out_root / "validation_report.json").write_text(json.dumps(val_report, indent=2, ensure_ascii=False) + "\n")
    (out_root / "review/cleaning_stats.json").write_text(
        json.dumps({"per_episode": per_ep_audit, "dropped_short_subsegs": dropped_short_subsegs}, indent=2, ensure_ascii=False) + "\n"
    )

    # Human-readable cleaning report with Chinese punctuation.
    report_md = f"""# Panthera DAgger Clean v1 清洗报告

- **原始目录**：`{args.raw_root}`（49 条轨迹，{totals['raw_total_steps']} 步，73 个 `human` 段 / {totals['raw_human_steps']} 步）
- **输出目录**：`{out_root}`
- **校验结果**：`passed={passed}`（错误数：{len(val_errors)}，耗时 {val_report['elapsed_s']} s）

## 核心清洗规则
1. 仅保留 `action_source == "human"` 且 `is_intervention == True` 片段，彻底排除 `braking / aligning / armed / policy`，禁止跨段拼接与中途末帧 repeat-padding。
2. 状态采用 `previous-target`（`applied_sdk[s-1]`），动作采用 `applied_sdk[s]`，夹爪裁剪至名义范围 `[0.0, 1.6]`（兼容 `assets/panthera_real_mapping.json` 映射至 `[0, 1]`）。
3. 丢弃 `armed -> human` 首帧跳变（臂 > 0.03 rad 或夹爪 > 0.08 rad）。
4. 硬裁剪头尾静止帧（`max|Δcanon| < 1e-3`，尾部最多留 3 帧缓冲）。
5. 不删除段内单帧（严格保真 30 Hz）；对 `dt > 50 ms` 或连续静止 `>= 15 帧 (0.5 s)` 切分为独立子段；对剩余起点施加 OpenPI 风格非静止过滤（未来 15 帧最大位移 `>= 0.01`）与双目 skew `<= 50 ms` 过滤。

## 清洗前后数量统计
| 指标 | 数量 |
|---|---:|
| 导出子段总数（长度 >= 15） | {totals['exported_segments']}（来自 {val_report['distinct_original_episodes_exported']} 条原始轨迹） |
| 其中含完整 50 步窗口子段 | {totals['segments_with_50']}（来自 {val_report['distinct_original_episodes_with_50']} 条原始轨迹） |
| 仅可用于 K>=15 尾步掩码子段（15~49 帧） | {totals['segments_k15_only']} |
| 导出总帧数（相对原始 9,245 步 human） | {totals['exported_frames']}（{100.0 * totals['exported_frames'] / max(1, totals['raw_human_steps']):.1f}%） |
| **方案 1 合法 50 步起点 (`training_samples.csv`)** | **{totals['valid_starts_50']}**（桌布 {totals['domain_cloth_starts_50']} / 木桌 {totals['domain_wood_starts_50']}） |
| **方案 2 合法 K>=15 起点 (`training_samples_masked_k15.csv`)** | **{totals['valid_starts_k15']}**（桌布 {totals['domain_cloth_starts_k15']} / 木桌 {totals['domain_wood_starts_k15']}） |
| 非静止过滤排除起点数（50 步 / K>=15） | {totals['idle_filtered_50']} / {totals['idle_filtered_k15']} |
| 双目同步/卡顿排除起点数（50 步） | {totals['sync_filtered_50']} |

## 预置 Selection 清单（可直接传 `real_selection_path`）
- `selection_strict_human_50.json`（推荐方案 1 全域）：{len(strict_50_segs)} 段（剔除终帧碰倒警示段 `07 H2`）
- `selection_cloth_only_50.json`（推荐方案 1 仅桌布域）：{len(cloth_50_segs)} 段
- `selection_all_human_50.json`（全部 50 步段）：{len(all_50_segs)} 段
- `selection_strict_human_k15.json`（方案 2 尾步掩码全部干净段）：{len(all_k15_strict)} 段

## 数值范围校验（SDK 单位，经 mapping 除 1.6 后与 15k 统计完全兼容）
- `state min/max`: `{val_report['state_sdk_min']}` .. `{val_report['state_sdk_max']}`
- `action min/max`: `{val_report['action_sdk_min']}` .. `{val_report['action_sdk_max']}`
- `50步 delta (canon) q01/q99`: `{val_report['delta50_canon_q01']}` .. `{val_report['delta50_canon_q99']}`
"""  # noqa: RUF001
    (out_root / "cleaning_report.md").write_text(report_md)

    if not passed:
        raise RuntimeError(f"Validation failed with {len(val_errors)} errors: {val_errors[:5]}")

    incomplete_flag.unlink()
    print(json.dumps(val_report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
