# Viva Dataset
# 10-frame structure (milestone images are CONDITIONING input):
# [0] blank, [1] state, [2] cam_left, [3] cam_right, [4] cam_high,
# [5] milestone_cam_left, [6] milestone_cam_right, [7] milestone_cam_high,
# [8] future_state, [9] value

import os
import bisect
import json
import torch
import numpy as np
from torch.utils.data import Dataset
from PIL import Image
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class VivaDataset(Dataset):
    """
    Viva Dataset: predicts future state + value + milestone images.

    - Future state is loaded from frame_index + future_offset.
    - Milestone images are loaded from a frame within the same episode
      selected by `_get_milestone_frame_idx` based on the per-frame
      stage_label. While stage labels are absent, the milestone falls
      back to the last frame of the episode.
    """

    def __init__(
        self,
        data_paths: Optional[List[str]] = None,
        video_height: int = 384,
        video_width: int = 320,
        state_stats: Optional[Dict] = None,
        skip_video_decoding: bool = False,
        max_samples: Optional[int] = None,
        future_offset: int = 75,
        task_configs: Optional[List[Dict]] = None,
        labels_paths: Optional[Dict[str, str]] = None,
        cosmos_labels_paths: Optional[Dict[str, str]] = None,
    ):
        self.video_height = video_height
        self.video_width = video_width
        self.max_samples = max_samples
        self.future_offset = future_offset
        self.labels_paths = labels_paths or {}
        self.cosmos_labels_paths = cosmos_labels_paths or {}

        self._subdataset_to_task_id = None
        self.task_configs = task_configs

        if task_configs is not None:
            all_data_paths = []
            self._subdataset_to_task_id = {}
            sub_ds_counter = 0
            for task_idx, tc in enumerate(task_configs):
                for dp in tc['data_paths']:
                    all_data_paths.append(dp)
                    self._subdataset_to_task_id[sub_ds_counter] = task_idx
                    sub_ds_counter += 1
            data_paths = all_data_paths
            logger.info(f"Multi-task mode: {len(task_configs)} tasks, "
                        f"{len(data_paths)} sub-datasets")
        else:
            if data_paths is None:
                raise ValueError("Either data_paths or task_configs must be provided")
        self._data_paths = data_paths

        if state_stats is not None:
            self.state_min = torch.tensor(state_stats['state_min'], dtype=torch.float32)
            self.state_max = torch.tensor(state_stats['state_max'], dtype=torch.float32)
        else:
            self.state_min = torch.tensor([-3.0] * 14, dtype=torch.float32)
            self.state_max = torch.tensor([3.0] * 14, dtype=torch.float32)

        from giga_datasets.datasets.dataset import load_dataset

        logger.info("=" * 60)
        logger.info("Loading LeRobot datasets (Viva)...")
        logger.info(f"  Future offset: {future_offset} frames")
        logger.info("=" * 60)

        configs = []
        for input_dir in data_paths:
            configs.append({
                "_class_name": "LeRobotDataset",
                "data_path": str(input_dir),
                "skip_video_decoding": skip_video_decoding,
            })

        self.lerobot_dataset = load_dataset(configs)
        logger.info(f"  Total samples: {len(self.lerobot_dataset)}")

        if not hasattr(self.lerobot_dataset, 'cumulative_sizes'):
            cumsum = []
            total = 0
            for ds in self.lerobot_dataset.datasets:
                total += len(ds)
                cumsum.append(total)
            self.lerobot_dataset.cumulative_sizes = cumsum

        self._subdataset_episode_lengths = []
        max_episode_length = 0
        for dataset in self.lerobot_dataset.datasets:
            sub_lengths = []
            meta = dataset.dataset.meta
            total_episodes = meta.info["total_episodes"]
            for episode_idx in range(total_episodes):
                length = int(meta.episodes[episode_idx]['length'])
                sub_lengths.append(length)
                max_episode_length = max(max_episode_length, length)
            self._subdataset_episode_lengths.append(sub_lengths)

        self.max_episode_length = max_episode_length

        # Per-subdataset (episode_index, frame_index) -> stage_label
        # and per-subdataset {episode_index: {stage_label: end_frame_index}}.
        # Both are None for sub-datasets without a JSONL labels file.
        self._labels_by_subds: List[Optional[Dict[Tuple[int, int], int]]] = []
        self._stage_ends_by_subds: List[Optional[Dict[int, Dict[int, int]]]] = []
        for sub_idx, dp in enumerate(self._data_paths):
            labels_file = self.labels_paths.get(str(dp))
            if not labels_file:
                self._labels_by_subds.append(None)
                self._stage_ends_by_subds.append(None)
                continue
            label_map = self._read_labels_jsonl(labels_file)
            label_map = self._forward_fill_labels(label_map)
            stage_ends = self._compute_stage_ends(
                label_map, self._subdataset_episode_lengths[sub_idx])
            n_frames = sum(
                len({fr for (ep, fr) in label_map if ep == e})
                for e in stage_ends
            )
            logger.info(f"  [sub {sub_idx}] loaded {len(label_map)} labels from "
                        f"{labels_file}; {len(stage_ends)} episodes covered, "
                        f"{n_frames} frames after fwd-fill")
            self._labels_by_subds.append(label_map)
            self._stage_ends_by_subds.append(stage_ends)

        # Per-subdataset (episode_index, frame_index) -> (correct, sim) from
        # the offline cosmos_predict2.5 labelling pass. None when no JSONL
        # is configured for the sub-dataset; samples without a row return
        # cosmos_correct=-1 (drop signal in sample_collector).
        self._cosmos_by_subds: List[Optional[Dict[Tuple[int, int], Tuple[int, float]]]] = []
        for sub_idx, dp in enumerate(self._data_paths):
            cm_file = self.cosmos_labels_paths.get(str(dp))
            if not cm_file:
                self._cosmos_by_subds.append(None)
                continue
            cm = self._read_cosmos_jsonl(cm_file)
            n_correct = sum(1 for (_c, _s) in cm.values() if _c == 1)
            logger.info(f"  [sub {sub_idx}] loaded {len(cm)} cosmos rows from "
                        f"{cm_file} ({n_correct} correct / {len(cm)-n_correct} wrong)")
            self._cosmos_by_subds.append(cm)

        logger.info(f"  Max episode length: {max_episode_length}")
        logger.info(f"  Video size: {video_height}x{video_width}")
        logger.info(f"  State range: [{self.state_min.min():.2f}, {self.state_max.max():.2f}]")

        self._total_samples = len(self.lerobot_dataset)
        self._sample_indices = None
        if self.max_samples is not None and self.max_samples > 0:
            self._effective_length = min(self.max_samples, self._total_samples)
            if self._effective_length < self._total_samples:
                rng = np.random.RandomState(42)
                self._sample_indices = rng.choice(
                    self._total_samples, size=self._effective_length, replace=False)
        else:
            self._effective_length = self._total_samples

    def _get_subdataset_index(self, global_idx: int) -> int:
        return bisect.bisect_right(self.lerobot_dataset.cumulative_sizes, global_idx)

    def __len__(self) -> int:
        return self._effective_length

    def _process_image(self, img) -> torch.Tensor:
        import torch.nn.functional as F
        if isinstance(img, torch.Tensor):
            if img.dim() == 3:
                image = img.float() if img.shape[0] == 3 else img.permute(2, 0, 1).float()
            else:
                image = img.float()
            if image.max() > 1.0:
                image = image / 255.0
        elif hasattr(img, 'convert'):
            img_np = np.array(img.convert('RGB')).astype(np.float32) / 255.0
            image = torch.from_numpy(img_np).permute(2, 0, 1)
        else:
            raise ValueError(f"Unsupported image type: {type(img)}")

        c, h, w = image.shape
        target_h, target_w = self.video_height, self.video_width
        scale = min(target_h / h, target_w / w)
        new_h, new_w = int(h * scale), int(w * scale)
        image = F.interpolate(image.unsqueeze(0), size=(new_h, new_w),
                              mode='bilinear', align_corners=False).squeeze(0)
        pad_h, pad_w = target_h - new_h, target_w - new_w
        image = F.pad(image, (pad_w // 2, pad_w - pad_w // 2,
                              pad_h // 2, pad_h - pad_h // 2), value=0)
        return image

    def _compute_value(self, frame_idx: int, episode_length: int) -> float:
        if episode_length <= 1:
            return 0.5
        return (episode_length - frame_idx - 1) / (episode_length - 1)

    def _normalize_state(self, state: torch.Tensor) -> torch.Tensor:
        state = torch.clamp(state, self.state_min, self.state_max)
        state_normalized = (state - self.state_min) / (self.state_max - self.state_min + 1e-8)
        return state_normalized * 2 - 1

    def _load_state(self, sample) -> torch.Tensor:
        state_raw = sample.get('observation.state', None)
        if state_raw is not None:
            if isinstance(state_raw, torch.Tensor):
                return self._normalize_state(state_raw.float())
            return self._normalize_state(torch.tensor(state_raw, dtype=torch.float32))
        return torch.zeros(14)

    @staticmethod
    def _read_labels_jsonl(path: str) -> Dict[Tuple[int, int], int]:
        """Parse a frame_labels.jsonl file -> {(episode_idx, frame_idx): detected_stage}."""
        out: Dict[Tuple[int, int], int] = {}
        with open(path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                ep = int(rec['episode_index'])
                fr = int(rec['frame_index'])
                out[(ep, fr)] = int(rec['detected'])
        return out

    @staticmethod
    def _read_cosmos_jsonl(path: str) -> Dict[Tuple[int, int], Tuple[int, float]]:
        """Parse a cosmos_labels.jsonl file produced by tools/run_cosmos_label.py
        -> {(episode_idx, frame_idx): (correct, sim)}.

        Expected schema per line:
          {"episode_index": int, "frame_index": int, "stage_label": int,
           "sim": float, "correct": 0 or 1}
        Rows with missing/-1 correct are skipped (treated as no signal).
        """
        out: Dict[Tuple[int, int], Tuple[int, float]] = {}
        with open(path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                c = int(rec.get('correct', -1))
                if c not in (0, 1):
                    continue
                ep = int(rec['episode_index'])
                fr = int(rec['frame_index'])
                sim = float(rec.get('sim', 0.0))
                out[(ep, fr)] = (c, sim)
        return out

    @staticmethod
    def _forward_fill_labels(
        label_map: Dict[Tuple[int, int], int],
    ) -> Dict[Tuple[int, int], int]:
        """Fill detected==-1 frames with the most recent detected stage in the
        same episode. Frames before the first detection in the episode get 0."""
        by_ep: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        for (ep, fr), stage in label_map.items():
            by_ep[ep].append((fr, stage))
        out: Dict[Tuple[int, int], int] = {}
        for ep, items in by_ep.items():
            items.sort(key=lambda x: x[0])
            cur = 0
            for fr, stage in items:
                if stage >= 0:
                    cur = stage
                out[(ep, fr)] = cur
        return out

    @staticmethod
    def _compute_stage_ends(
        label_map: Dict[Tuple[int, int], int],
        episode_lengths: List[int],
    ) -> Dict[int, Dict[int, int]]:
        """For each (episode, stage), compute the last frame_index of that stage
        within the episode. Stages that never appear in an episode get
        episode_length - 1 (fallback = end of episode)."""
        by_ep: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        for (ep, fr), stage in label_map.items():
            by_ep[ep].append((fr, stage))
        out: Dict[int, Dict[int, int]] = {}
        for ep, items in by_ep.items():
            items.sort(key=lambda x: x[0])
            ends: Dict[int, int] = {}
            for fr, stage in items:
                ends[stage] = fr  # later frames overwrite -> final occurrence wins
            out[ep] = ends
        return out

    def _load_stage_label(
        self, sample, sub_ds_idx: int, episode_index: int, frame_index: int,
    ) -> int:
        """Prefer the JSONL label map for this sub-dataset; else read from sample."""
        lm = self._labels_by_subds[sub_ds_idx] if self._labels_by_subds else None
        if lm is not None:
            v = lm.get((int(episode_index), int(frame_index)))
            if v is not None:
                return int(v)
        v = sample.get('stage_label', sample.get('observation.stage_label', None))
        if v is None:
            return 0
        if isinstance(v, torch.Tensor):
            return int(v.item())
        return int(v)

    def _get_milestone_frame_idx(
        self, sub_ds_idx: int, episode_index: int,
        frame_index: int, episode_length: int,
        stage_label: int,
    ) -> int:
        """
        Map (current frame, stage_label) -> milestone frame index within
        the episode. With JSONL labels loaded, returns the last frame of
        the current stage (i.e., the stage-completion frame). Without
        labels, falls back to the last frame of the episode.
        """
        stage_ends = (self._stage_ends_by_subds[sub_ds_idx]
                      if self._stage_ends_by_subds else None)
        if stage_ends is not None:
            ep_ends = stage_ends.get(int(episode_index))
            if ep_ends is not None:
                end = ep_ends.get(int(stage_label))
                if end is not None:
                    return int(end)
        return episode_length - 1

    def _load_cam_images(self, sample) -> Dict[str, torch.Tensor]:
        cam_high_raw = sample.get('observation.images.cam_high', None)
        cam_left_raw = sample.get('observation.images.cam_left_wrist', None)
        cam_right_raw = sample.get('observation.images.cam_right_wrist', None)
        zero = lambda: torch.zeros(3, self.video_height, self.video_width)
        return {
            'cam_high': self._process_image(cam_high_raw) if cam_high_raw is not None else zero(),
            'cam_left_wrist': self._process_image(cam_left_raw) if cam_left_raw is not None else zero(),
            'cam_right_wrist': self._process_image(cam_right_raw) if cam_right_raw is not None else zero(),
        }

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        try:
            actual_idx = idx
            if self._sample_indices is not None:
                actual_idx = int(self._sample_indices[idx])

            sample = self.lerobot_dataset[actual_idx]

            sub_ds_idx = self._get_subdataset_index(actual_idx)
            frame_index = sample['frame_index'].item() if isinstance(sample['frame_index'], torch.Tensor) else sample['frame_index']
            episode_index = sample['episode_index'].item() if isinstance(sample['episode_index'], torch.Tensor) else sample['episode_index']
            episode_length = self._subdataset_episode_lengths[sub_ds_idx][episode_index]

            state_normalized = self._load_state(sample)
            stage_label = self._load_stage_label(
                sample, sub_ds_idx, episode_index, frame_index)

            cur_imgs = self._load_cam_images(sample)
            cam_high = cur_imgs['cam_high']
            cam_left_wrist = cur_imgs['cam_left_wrist']
            cam_right_wrist = cur_imgs['cam_right_wrist']

            future_frame_idx = min(frame_index + self.future_offset, episode_length - 1)
            delta = future_frame_idx - frame_index

            if delta > 0:
                future_actual_idx = actual_idx + delta
                future_sample = self.lerobot_dataset[future_actual_idx]
                future_state_normalized = self._load_state(future_sample)
            else:
                future_state_normalized = state_normalized.clone()

            milestone_frame_idx = self._get_milestone_frame_idx(
                sub_ds_idx, episode_index, frame_index, episode_length, stage_label)
            milestone_frame_idx = max(0, min(milestone_frame_idx, episode_length - 1))
            ms_delta = milestone_frame_idx - frame_index
            if ms_delta != 0:
                milestone_sample = self.lerobot_dataset[actual_idx + ms_delta]
                ms_imgs = self._load_cam_images(milestone_sample)
            else:
                ms_imgs = cur_imgs

            value = self._compute_value(frame_index, episode_length)
            value_normalized = value * 2 - 1
            task_id = self._subdataset_to_task_id[sub_ds_idx] if self._subdataset_to_task_id else 0

            cm = self._cosmos_by_subds[sub_ds_idx] if self._cosmos_by_subds else None
            if cm is not None:
                hit = cm.get((int(episode_index), int(frame_index)))
                cosmos_correct = int(hit[0]) if hit is not None else -1
                cosmos_sim = float(hit[1]) if hit is not None else 0.0
            else:
                cosmos_correct = -1
                cosmos_sim = 0.0

            return {
                'cam_high': cam_high,
                'cam_left_wrist': cam_left_wrist,
                'cam_right_wrist': cam_right_wrist,
                'milestone_cam_high': ms_imgs['cam_high'],
                'milestone_cam_left_wrist': ms_imgs['cam_left_wrist'],
                'milestone_cam_right_wrist': ms_imgs['cam_right_wrist'],
                'state': state_normalized,
                'future_state': future_state_normalized,
                'value': torch.tensor(value, dtype=torch.float32),
                'value_normalized': torch.tensor(value_normalized, dtype=torch.float32),
                'stage_label': torch.tensor(stage_label, dtype=torch.long),
                'frame_idx': frame_index,
                'episode_length': episode_length,
                'future_frame_idx': future_frame_idx,
                'milestone_frame_idx': milestone_frame_idx,
                'task_id': task_id,
                'cosmos_correct': torch.tensor(cosmos_correct, dtype=torch.long),
                'cosmos_sim': torch.tensor(cosmos_sim, dtype=torch.float32),
            }

        except Exception as e:
            logger.warning(f"Error loading sample idx={idx}: {e}")
            dummy_img = torch.zeros(3, self.video_height, self.video_width)
            return {
                'cam_high': dummy_img.clone(), 'cam_left_wrist': dummy_img.clone(),
                'cam_right_wrist': dummy_img.clone(),
                'milestone_cam_high': dummy_img.clone(),
                'milestone_cam_left_wrist': dummy_img.clone(),
                'milestone_cam_right_wrist': dummy_img.clone(),
                'state': torch.zeros(14),
                'future_state': torch.zeros(14),
                'value': torch.tensor(0.5), 'value_normalized': torch.tensor(0.0),
                'stage_label': torch.tensor(0, dtype=torch.long),
                'frame_idx': 0, 'episode_length': 1, 'future_frame_idx': 0,
                'milestone_frame_idx': 0, 'task_id': 0,
                'cosmos_correct': torch.tensor(-1, dtype=torch.long),
                'cosmos_sim': torch.tensor(0.0, dtype=torch.float32),
            }


def viva_collate_fn(batch):
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None
    return {
        'cam_high': torch.stack([b['cam_high'] for b in batch]),
        'cam_left_wrist': torch.stack([b['cam_left_wrist'] for b in batch]),
        'cam_right_wrist': torch.stack([b['cam_right_wrist'] for b in batch]),
        'milestone_cam_high': torch.stack([b['milestone_cam_high'] for b in batch]),
        'milestone_cam_left_wrist': torch.stack([b['milestone_cam_left_wrist'] for b in batch]),
        'milestone_cam_right_wrist': torch.stack([b['milestone_cam_right_wrist'] for b in batch]),
        'state': torch.stack([b['state'] for b in batch]),
        'future_state': torch.stack([b['future_state'] for b in batch]),
        'value': torch.stack([b['value'] for b in batch]),
        'value_normalized': torch.stack([b['value_normalized'] for b in batch]),
        'stage_label': torch.stack([b['stage_label'] for b in batch]),
        'frame_idx': torch.tensor([b['frame_idx'] for b in batch]),
        'episode_length': torch.tensor([b['episode_length'] for b in batch]),
        'future_frame_idx': torch.tensor([b['future_frame_idx'] for b in batch]),
        'milestone_frame_idx': torch.tensor([b['milestone_frame_idx'] for b in batch]),
        'task_id': torch.tensor([b['task_id'] for b in batch], dtype=torch.long),
        'cosmos_correct': torch.stack([b['cosmos_correct'] for b in batch]),
        'cosmos_sim': torch.stack([b['cosmos_sim'] for b in batch]),
    }


def compute_dataset_state_stats(data_paths):
    """Compute state min/max statistics across all datasets."""
    from giga_datasets.datasets.dataset import load_dataset

    configs = [{"_class_name": "LeRobotDataset", "data_path": str(p),
                "skip_video_decoding": True} for p in data_paths]
    dataset = load_dataset(configs)

    all_states = []
    for i in range(len(dataset)):
        sample = dataset[i]
        state = sample.get('observation.state', None)
        if state is not None:
            if isinstance(state, torch.Tensor):
                all_states.append(state.float().numpy())
            else:
                all_states.append(np.array(state, dtype=np.float32))

    if not all_states:
        return {'state_min': [-3.0] * 14, 'state_max': [3.0] * 14}

    all_states = np.stack(all_states, axis=0)
    return {
        'state_min': all_states.min(axis=0).tolist(),
        'state_max': all_states.max(axis=0).tolist(),
    }
