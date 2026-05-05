"""Offline cosmos_predict2.5 milestone labelling pass.

Produces a JSONL of rows
    {"episode_index": int, "frame_index": int, "stage_label": int,
     "sim": float, "correct": 0|1}
which `viva_dataset.VivaDataset(cosmos_labels_paths=...)` consumes to drive
the value-side contrastive term in `train.py` (config.training.cosmos_contrast).

Pipeline (per frame):
  1. Read the current cam_high frame from the LeRobot dataset (decord).
  2. Look up the current stage_label and the true milestone frame index
     (last frame of that stage in the same episode) from a JSONL produced
     earlier by `tools/collect_milestone_data.py`.
  3. Call cosmos `generate_vid2world(prompt, image_tensor)` with the
     per-stage prompt. Take the last frame of the predicted clip as the
     predicted milestone image.
  4. Compute DINOv2 cosine similarity between predicted and true milestone
     images.
  5. correct = 1 if sim >= sim_threshold else 0.

Run inside the cosmos_predict2.5 venv:
    cd /vePFS-East/comp_robot/zundong/cosmos-predict2.5
    .venv/bin/python /vePFS-East/comp_robot/zundong/MM-value/tools/run_cosmos_label.py \\
        --data-path  /path/to/lerobot_dataset \\
        --stage-jsonl /path/to/frame_labels.jsonl \\
        --prompts-json /path/to/stage_prompts.json \\
        --task-id fold_clothes \\
        --ckpt /vePFS-East/comp_robot/zundong/cosmos-predict2.5/.outputs/cosmos_predict_v2p5/video2world/2b_single_milestones/checkpoints_pt/iter_000010000 \\
        --experiment predict2_video2world_training_2b_single_milestones \\
        --output cosmos_labels/fold_clothes_a.jsonl

The script samples one frame every `--stride` (default 5) — full per-frame
labelling is ~1-30s per call, so dense labelling on a 100k-frame dataset is
not realistic. Frames without a row default to cosmos_correct=-1 in the
dataset (drop signal), which is fine.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger("cosmos_label")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")


# ---------------------------------------------------------------------------
# LeRobot v2 minimal reader (no `lerobot` package dependency).
# ---------------------------------------------------------------------------

def _load_episode_lengths(data_path: Path) -> Dict[int, int]:
    """Read meta/episodes.jsonl -> {episode_index: length}."""
    out: Dict[int, int] = {}
    f = data_path / "meta" / "episodes.jsonl"
    with f.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            out[int(rec["episode_index"])] = int(rec["length"])
    return out


def _video_path(data_path: Path, cam_key: str, episode_index: int) -> Path:
    """LeRobot v2 chunked-video layout."""
    chunk = episode_index // 1000
    return (data_path / "videos" / f"chunk-{chunk:03d}"
            / cam_key / f"episode_{episode_index:06d}.mp4")


def _read_frame(video_path: Path, frame_index: int) -> np.ndarray:
    """Return a single RGB uint8 HxWx3 frame from `video_path`."""
    import decord
    decord.bridge.set_bridge("native")
    vr = decord.VideoReader(str(video_path))
    frame = vr[int(frame_index)].asnumpy()  # HxWx3 uint8
    return frame


# ---------------------------------------------------------------------------
# Stage labels + milestone frame lookup (mirrors viva_dataset.py logic).
# ---------------------------------------------------------------------------

def _read_stage_jsonl(path: Path) -> Dict[Tuple[int, int], int]:
    out: Dict[Tuple[int, int], int] = {}
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            out[(int(rec["episode_index"]), int(rec["frame_index"]))] = int(rec["detected"])
    return out


def _forward_fill(label_map: Dict[Tuple[int, int], int]) -> Dict[Tuple[int, int], int]:
    """Same semantics as VivaDataset._forward_fill_labels."""
    by_ep: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for (ep, fr), st in label_map.items():
        by_ep[ep].append((fr, st))
    out: Dict[Tuple[int, int], int] = {}
    for ep, items in by_ep.items():
        items.sort(key=lambda x: x[0])
        cur = 0
        for fr, st in items:
            if st >= 0:
                cur = st
            out[(ep, fr)] = cur
    return out


def _stage_ends(label_map: Dict[Tuple[int, int], int]) -> Dict[int, Dict[int, int]]:
    by_ep: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for (ep, fr), st in label_map.items():
        by_ep[ep].append((fr, st))
    out: Dict[int, Dict[int, int]] = {}
    for ep, items in by_ep.items():
        items.sort(key=lambda x: x[0])
        ends: Dict[int, int] = {}
        for fr, st in items:
            ends[st] = fr
        out[ep] = ends
    return out


# ---------------------------------------------------------------------------
# DINOv2 similarity (uses huggingface transformers, available in cosmos venv).
# ---------------------------------------------------------------------------

class DinoSim:
    def __init__(self, model_name: str = "facebook/dinov2-base", device: str = "cuda"):
        from transformers import AutoImageProcessor, AutoModel
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device).eval()
        self.device = device

    @torch.no_grad()
    def embed(self, image_uint8_hwc: np.ndarray) -> torch.Tensor:
        """Return a unit-normalized [D] embedding."""
        from PIL import Image
        pil = Image.fromarray(image_uint8_hwc)
        inputs = self.processor(images=pil, return_tensors="pt").to(self.device)
        out = self.model(**inputs)
        feat = out.last_hidden_state[:, 0]  # CLS token [1, D]
        feat = torch.nn.functional.normalize(feat, dim=-1)
        return feat.squeeze(0).float()

    def cosine(self, a_hwc: np.ndarray, b_hwc: np.ndarray) -> float:
        ea = self.embed(a_hwc)
        eb = self.embed(b_hwc)
        return float((ea * eb).sum().item())


# ---------------------------------------------------------------------------
# Cosmos inference wrapper.
# ---------------------------------------------------------------------------

class CosmosPredictor:
    def __init__(
        self, ckpt_path: str, experiment: str,
        config_file: str = "cosmos_predict2/_src/predict2/configs/video2world/config.py",
        offload_text_encoder: bool = True,
        offload_tokenizer: bool = True,
    ):
        from cosmos_predict2._src.predict2.inference.video2world import Video2WorldInference
        self.pipe = Video2WorldInference(
            experiment_name=experiment,
            ckpt_path=ckpt_path,
            s3_credential_path="",
            context_parallel_size=1,
            config_file=config_file,
            experiment_opts=[],
            offload_diffusion_model=False,
            offload_text_encoder=offload_text_encoder,
            offload_tokenizer=offload_tokenizer,
        )

    @torch.no_grad()
    def predict_last_frame(
        self, prompt: str, image_uint8_hwc: np.ndarray,
        resolution: str = "192,320",
        num_video_frames: int = 77, num_steps: int = 35,
        guidance: float = 7, seed: int = 1,
    ) -> np.ndarray:
        """Return the last predicted frame as HxWx3 uint8."""
        # input_path accepts torch.Tensor — feed the current cam frame as
        # a [1, 3, 1, H, W] tensor in [-1, 1] (the format vid2world expects).
        img = torch.from_numpy(image_uint8_hwc).float() / 255.0
        img = img.permute(2, 0, 1).unsqueeze(0).unsqueeze(2) * 2.0 - 1.0
        img = img.to("cuda")
        video = self.pipe.generate_vid2world(
            prompt=prompt,
            input_path=img,
            num_video_frames=num_video_frames,
            num_latent_conditional_frames=1,
            resolution=resolution,
            seed=seed,
            num_steps=num_steps,
            guidance=guidance,
        )
        # video: [B=1, C=3, T, H, W] in [-1, 1]
        last = video[0, :, -1].clamp(-1, 1).float().cpu()
        last = ((last + 1.0) * 127.5).round().to(torch.uint8)
        return last.permute(1, 2, 0).numpy()


# ---------------------------------------------------------------------------
# Main.
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-path", required=True, type=Path)
    ap.add_argument("--stage-jsonl", required=True, type=Path,
                    help="JSONL of stage labels (same schema as labels_paths).")
    ap.add_argument("--prompts-json", required=True, type=Path,
                    help='{"task_id": ["stage0 prompt", "stage1 prompt", ...]}')
    ap.add_argument("--task-id", required=True, type=str,
                    help="Key into prompts-json for the per-stage prompt list.")
    ap.add_argument("--ckpt", required=True, type=str)
    ap.add_argument("--experiment", required=True, type=str,
                    help="Cosmos experiment name (matches the training config).")
    ap.add_argument("--output", required=True, type=Path)

    ap.add_argument("--cam-key", default="observation.images.cam_high")
    ap.add_argument("--resolution", default="192,320")
    ap.add_argument("--num-video-frames", type=int, default=77)
    ap.add_argument("--num-steps", type=int, default=35)
    ap.add_argument("--guidance", type=float, default=7.0)

    ap.add_argument("--stride", type=int, default=5,
                    help="Sample every N-th frame within each episode (cosmos is slow).")
    ap.add_argument("--episode-start", type=int, default=0)
    ap.add_argument("--episode-end", type=int, default=None,
                    help="Exclusive; default = all episodes.")
    ap.add_argument("--sim-threshold", type=float, default=0.55,
                    help="Cosine sim above which `correct` = 1 (DINOv2 CLS).")
    ap.add_argument("--dino-model", default="facebook/dinov2-base")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)

    prompts = json.loads(args.prompts_json.read_text())[args.task_id]
    logger.info(f"Loaded {len(prompts)} per-stage prompts for task {args.task_id}")

    ep_lengths = _load_episode_lengths(args.data_path)
    logger.info(f"Dataset has {len(ep_lengths)} episodes")

    label_map = _forward_fill(_read_stage_jsonl(args.stage_jsonl))
    stage_ends = _stage_ends(label_map)
    logger.info(f"Loaded stage labels covering {len(stage_ends)} episodes")

    dino = DinoSim(model_name=args.dino_model, device=args.device)
    cosmos = CosmosPredictor(ckpt_path=args.ckpt, experiment=args.experiment)

    eps = sorted(ep_lengths.keys())
    if args.episode_end is not None:
        eps = [e for e in eps if e < args.episode_end]
    eps = [e for e in eps if e >= args.episode_start]

    n_written = 0
    with args.output.open("w") as out_f:
        for ep in eps:
            length = ep_lengths[ep]
            ep_ends = stage_ends.get(ep, {})
            if not ep_ends:
                logger.info(f"  ep {ep}: no stage labels, skipping")
                continue
            video = args.data_path  # only used for path construction below
            video_file = _video_path(video, args.cam_key, ep)
            if not video_file.exists():
                logger.warning(f"  ep {ep}: missing video {video_file}")
                continue

            # Cache true milestone frames (one per stage) for this episode.
            ms_frames: Dict[int, np.ndarray] = {}
            for stage, ms_idx in ep_ends.items():
                ms_idx = max(0, min(int(ms_idx), length - 1))
                ms_frames[stage] = _read_frame(video_file, ms_idx)

            for fr in range(0, length, args.stride):
                stage = label_map.get((ep, fr))
                if stage is None or stage not in ms_frames:
                    continue
                if stage >= len(prompts):
                    logger.warning(f"  ep {ep} fr {fr}: stage {stage} >= "
                                   f"len(prompts) {len(prompts)}, skipping")
                    continue

                cur = _read_frame(video_file, fr)
                pred = cosmos.predict_last_frame(
                    prompt=prompts[stage],
                    image_uint8_hwc=cur,
                    resolution=args.resolution,
                    num_video_frames=args.num_video_frames,
                    num_steps=args.num_steps,
                    guidance=args.guidance,
                )
                sim = dino.cosine(pred, ms_frames[stage])
                correct = 1 if sim >= args.sim_threshold else 0

                out_f.write(json.dumps({
                    "episode_index": ep,
                    "frame_index": fr,
                    "stage_label": int(stage),
                    "sim": round(sim, 6),
                    "correct": correct,
                }) + "\n")
                out_f.flush()
                n_written += 1
                if n_written % 50 == 0:
                    logger.info(f"  wrote {n_written} rows (ep={ep}, fr={fr}, "
                                f"stage={stage}, sim={sim:.3f})")

    logger.info(f"Done. Wrote {n_written} rows to {args.output}")


if __name__ == "__main__":
    main()
