import time
from collections import deque

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from model import SimpleTCN
from pose_utils import MAX_GAP, MIN_CONF, WINDOW_SECONDS, window_from_interpolated

SOURCE = 0 #or path
SHOW = True
YOLO_PATH = "models/yolo11n-pose.pt"
TCN_PATH = "models/fall_tcn.pt"
TRACKER = "trackers/deepocsort_byte.yaml"
DET_CONF = 0.15

LOST_FRAMES = 30
FALL_THRESHOLD = 0.5
ALARM_SECONDS = 0.5
COOLDOWN_SECONDS = 5.0

YOLO_DEVICE = 0 if torch.cuda.is_available() else "cpu"
TORCH_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MISSING = np.full((17, 3), np.nan, dtype=np.float32)
MISSING[:, 2] = 0


class PersonBuffer:
    def __init__(self):
        self.times = deque()
        self.keypoints = deque()
        self.missed = 0
        self.n_frames = 0
        self.anchor = [None] * 17

    def add(self, t, keypoints, seen):
        keypoints = keypoints.copy()
        frame = self.n_frames
        self.n_frames += 1

        valid = (np.isfinite(keypoints[:, :2]).all(axis=1)
                 & (keypoints[:, 2] > MIN_CONF))
        for joint in np.flatnonzero(valid):
            if self.anchor[joint] is not None:
                left, ax, ay = self.anchor[joint]
                gap = frame - left - 1
                if 0 < gap <= MAX_GAP:
                    bx, by = keypoints[joint, :2]
                    for k in range(1, gap + 1):      # k-й кадр после опорного
                        alpha = k / (gap + 1)
                        row = self.keypoints[len(self.keypoints) - gap - 1 + k]
                        row[joint, 0] = ax + alpha * (bx - ax)
                        row[joint, 1] = ay + alpha * (by - ay)
                        row[joint, 2] = 0.0
            self.anchor[joint] = (frame, *keypoints[joint, :2])

        self.times.append(t)
        self.keypoints.append(keypoints)
        self.missed = 0 if seen else self.missed + 1

        # до окна оставляем один кадр (нужен только для проверки ready)
        while len(self.times) > 1 and self.times[1] <= t - WINDOW_SECONDS + 1e-3:
            self.times.popleft()
            self.keypoints.popleft()

    def ready(self):
        return self.times[0] <= self.times[-1] - WINDOW_SECONDS + 1e-3

    def window(self):
        return window_from_interpolated(np.asarray(self.keypoints), np.asarray(self.times))


class FallManager:
    def __init__(self):
        self.above_since = {}
        self.last_alarm = {}

    def update(self, track_id, t, p_fall):
        if p_fall < FALL_THRESHOLD:
            self.above_since.pop(track_id, None)
            return False

        since = self.above_since.setdefault(track_id, t)
        if t - since < ALARM_SECONDS:
            return False
        if t - self.last_alarm.get(track_id, -np.inf) < COOLDOWN_SECONDS:
            return False

        self.last_alarm[track_id] = t
        return True


def track_people(yolo, frame):
    result = yolo.track(frame, persist=True, verbose=False, conf=DET_CONF,
                        tracker=TRACKER, device=YOLO_DEVICE)[0]
    if not result.boxes.is_track:
        return {}

    ids = result.boxes.id.int().tolist()
    boxes = result.boxes.xyxy.cpu().numpy()
    keypoints = result.keypoints.data.cpu().numpy()
    return {i: (b, k) for i, b, k in zip(ids, boxes, keypoints)}


def main():
    yolo = YOLO(YOLO_PATH)
    tcn = SimpleTCN().to(TORCH_DEVICE)
    tcn.load_state_dict(torch.load(TCN_PATH, map_location=TORCH_DEVICE))
    tcn.eval()

    cap = cv2.VideoCapture(SOURCE)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    from_file = isinstance(SOURCE, str)
    fps = cap.get(cv2.CAP_PROP_FPS)

    buffers = {}
    manager = FallManager()
    probs = {}
    frame_idx = 0

    previous_time = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = frame_idx / fps if from_file else time.monotonic()
        frame_idx += 1

        people = track_people(yolo, frame)

        for track_id, (box, keypoints) in people.items():
            buffers.setdefault(track_id, PersonBuffer()).add(t, keypoints, seen=True)

        for track_id, buffer in list(buffers.items()):
            if track_id in people:
                continue
            if buffer.missed >= LOST_FRAMES:
                del buffers[track_id]
                probs.pop(track_id, None)
            else:
                buffer.add(t, MISSING, seen=False)

        ready = [i for i, b in buffers.items() if b.ready()]
        if ready:
            X = torch.from_numpy(np.stack([buffers[i].window() for i in ready]))
            with torch.no_grad():
                p = torch.softmax(tcn(X.to(TORCH_DEVICE)), dim=1)[:, 1].cpu().numpy()

            for track_id, p_fall in zip(ready, p):
                probs[track_id] = float(p_fall)
                if manager.update(track_id, t, p_fall):
                    print(f"[{time.strftime('%H:%M:%S')}] ПАДЕНИЕ: человек {track_id}, "
                          f"p={p_fall:.2f}, t={t:.1f} с")

        if SHOW:
            for track_id, (box, _) in people.items():
                alarm = t - manager.last_alarm.get(track_id, -np.inf) < 5
                color = (0, 0, 255) if alarm else (0, 255, 0)
                x1, y1, x2, y2 = box.astype(int)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"{track_id}: {probs[track_id]:.2f}" if track_id in probs else f"{track_id}"
                cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.imshow("Fall detection", frame)
            current_time = time.perf_counter()
            dt = current_time - previous_time
            previous_time = current_time

            if dt > 0:
                current_fps = 1.0 / dt
                fps = 0.8 * fps + 0.2 * current_fps

            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
