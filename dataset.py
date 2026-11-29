from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Subset
from pose_utils import MARGIN, make_window, normalize_keypoints


def choose_val_videos(class_counts, val_ratio=0.2, n_trials=20000, seed=0):
    counts = np.asarray(class_counts, dtype=np.float64)
    n_videos = len(counts)
    if (counts.sum(axis=1) > 0).sum() < 2:
        raise ValueError("Нужно минимум два видео с окнами")

    totals = counts.sum(axis=0)
    target = totals * val_ratio
    scale = np.maximum(totals, 1.0)
    can_split = (counts > 0).sum(axis=0) >= 2

    rng = np.random.default_rng(seed)
    best_mask, best_error = None, np.inf

    for _ in range(n_trials):
        mask = rng.random(n_videos) < val_ratio
        val = counts[mask].sum(axis=0)
        if val.sum() == 0 or val.sum() == totals.sum():
            continue

        error = (np.abs(val - target) / scale).sum()
        error += (can_split & ((val == 0) | (val == totals))).sum()

        if error < best_error:
            best_mask, best_error = mask, error

    if best_mask is None:
        raise ValueError("Не удалось подобрать разбиение — увеличьте n_trials")

    return set(np.flatnonzero(best_mask).tolist())

def split_dataset(dataset, val_ratio=0.2):
    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio должен быть между 0 и 1")

    val_videos = choose_val_videos(dataset.class_counts, val_ratio)

    train_indices = []
    val_indices = []

    for video_idx in range(len(dataset.class_counts)):
        start = int(dataset.offsets[video_idx])
        end = int(dataset.offsets[video_idx + 1])

        if video_idx in val_videos:
            val_indices.extend(range(start, end))
        else:
            train_indices.extend(range(start, end))

    if not train_indices or not val_indices:
        raise ValueError("Обучающая или валидационная выборка пуста")

    for name, indices in (("train", train_indices), ("val", val_indices)):
        labels = np.array([dataset.index[i][3] for i in indices])
        print(f"{name}: no_fall={int((labels == 0).sum())} fall={int((labels == 1).sum())}")

    return (
        Subset(dataset, train_indices),
        Subset(dataset, val_indices)
    )

class MyDataset(Dataset):
    def __init__(self, stride=5, window_frames=30, window_seconds=3,
                 ambiguous_seconds=0.5, in_memory=True):
        self.window_frames = window_frames
        self.in_memory = in_memory
        self.files = sorted(Path("data/processed").glob("*.npz"))

        self.keypoints = []
        self.index = []
        self.class_counts = []
        self.fps = []

        for video_idx, path in enumerate(self.files):
            with np.load(path) as data:
                labels = data["labels"].astype(np.int64)
                fps = float(data["fps"])
                if in_memory:
                    self.keypoints.append(data["keypoints"].astype(np.float32))
            self.fps.append(fps)

            window_size = round(fps * window_seconds)
            margin = max(1, round(fps * ambiguous_seconds))

            counts = [0, 0]
            for start in range(0, len(labels) - window_size + 1, stride):
                end = start + window_size
                y = int(labels[end - 1])
                if (labels[end - margin:end] != y).any():
                    continue

                self.index.append((video_idx, start, end, y))
                counts[y] += 1

            self.class_counts.append(counts)
            frames_per_class = np.bincount(labels, minlength=2)
            for c, name in enumerate(("no_fall", "fall")):
                if frames_per_class[c] > 0 and counts[c] == 0:
                    print(f"[!] {path.name}: {frames_per_class[c]} кадров {name}, "
                          f"но ни одного окна {name} (окно {window_size} кадров)")

        self.window_counts = [sum(c) for c in self.class_counts]
        self.offsets = np.cumsum([0] + self.window_counts)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        video_idx, start, end, y = self.index[idx]
        lo = max(0, start - MARGIN)   # запас кадров до окна для интерполяции

        if self.in_memory:
            keypoints = self.keypoints[video_idx][lo:end]
        else:
            with np.load(self.files[video_idx]) as data:
                keypoints = data["keypoints"][lo:end]

        times = np.arange(lo, end) / self.fps[video_idx]
        X = make_window(keypoints.astype(np.float32), times)

        return (
            torch.from_numpy(X),
            torch.tensor(y, dtype=torch.long)
        )

if __name__ == "__main__":
    dataset = MyDataset(
        stride=5,
        window_frames=30,
        window_seconds=3
    )

    print("Всего окон:", len(dataset))
    print("Окон по видео:", dataset.window_counts)
    print("Окон [no_fall, fall] по видео:", dataset.class_counts)
    print("Смещения:", dataset.offsets)

    X, y = dataset[0]

    print("X:", X.shape, X.dtype)
    print("y:", y)
    print("NaN:", torch.isnan(X).sum().item())

    train_dataset, val_dataset = split_dataset(
        dataset,
        val_ratio=0.2
    )

    print("Всего окон:", len(dataset))
    print("Обучение:", len(train_dataset))
    print("Валидация:", len(val_dataset))

    X = np.zeros((2, 17, 3), dtype=np.float32)

    X[0, :, 0] = np.arange(17)
    X[0, :, 1] = np.arange(17) * 2
    X[1, :, :2] = X[0, :, :2] + [10, 20]
    X[:, :, 2] = 1.0

    Y = normalize_keypoints(X)

    delta = Y[1, :, :2] - Y[0, :, :2]

    print(delta.mean(axis=0))