import time
from collections import deque

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from model import SimpleTCN
from pose_utils import MARGIN, WINDOW_SECONDS, make_window

SOURCE = 0#or path
SHOW = True
YOLO_PATH = "models/yolo11n-pose.pt"
TCN_PATH = "models/fall_tcn.pt"
TRACKER = "bytetrack.yaml"
DET_CONF = 0.15

LOST_SECONDS = 4.0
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
        self.last_seen = None

    def add(self, t, keypoints, seen):
        self.times.append(t)
        self.keypoints.append(keypoints)
        if seen:
            self.last_seen = t

        while (len(self.times) > MARGIN
               and self.times[MARGIN] <= t - WINDOW_SECONDS + 1e-3):
            self.times.popleft()
            self.keypoints.popleft()

    def ready(self):
        # самый старый кадр уже вне окна -> окно покрыто целиком
        return self.times[0] <= self.times[-1] - WINDOW_SECONDS + 1e-3

    def window(self):
        return make_window(np.asarray(self.keypoints), np.asarray(self.times))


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
    from_file = isinstance(SOURCE, str)
    fps = cap.get(cv2.CAP_PROP_FPS)

    buffers = {}
    manager = FallManager()
    probs = {}
    frame_idx = 0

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
            if t - buffer.last_seen > LOST_SECONDS:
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
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
