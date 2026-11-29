import time
from collections import deque

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from model import SimpleTCN
from pose_utils import MAX_GAP, MIN_CONF, WINDOW_SECONDS, window_from_interpolated

SOURCE = 0 #or path
SHOW = False
YOLO_PATH = "models/yolo11n-pose.pt"
TCN_PATH = "models/fall_tcn.pt"
TRACKER = "trackers/deepocsort_byte.yaml"
DET_CONF = 0.15

CAMERA_SIZE = (640, 480)       # разрешение, которое просим у веб-камеры; None — как отдаёт камера. Для видеофайла не действует
YOLO_IMGSZ = 640               # до какого размера YOLO сжимает кадр: 640 / 480 / 320. Главный регулятор скорости
STATS_SECONDS = 1.0               # как часто печатать FPS и т. д. в консоль при SHOW = False

LOST_FRAMES = 30
FALL_THRESHOLD = 0.5
ALARM_SECONDS = 0.5
COOLDOWN_SECONDS = 5.0

YOLO_DEVICE = 0 if torch.cuda.is_available() else "cpu"
TORCH_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MISSING = np.full((17, 3), np.nan, dtype=np.float32)
MISSING[:, 2] = 0

WINDOW_NAME = "Fall detection"
WINDOW_SIZE = (960, 540)       # начальный размер окна; дальше тянется мышью

# пары суставов COCO, соединённые линиями (номера — как в README)
SKELETON = [
    (15, 13), (13, 11), (16, 14), (14, 12), (11, 12),   # ноги и таз
    (5, 11), (6, 12), (5, 6),                           # корпус
    (5, 7), (7, 9), (6, 8), (8, 10),                    # руки
    (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),  # голова
]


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
                        tracker=TRACKER, device=YOLO_DEVICE, imgsz=YOLO_IMGSZ)[0]
    if not result.boxes.is_track:
        return {}

    ids = result.boxes.id.int().tolist()
    boxes = result.boxes.xyxy.cpu().numpy()
    keypoints = result.keypoints.data.cpu().numpy()
    return {i: (b, k) for i, b, k in zip(ids, boxes, keypoints)}


def draw_person(frame, box, keypoints, label, color):
    x1, y1, x2, y2 = box.astype(int)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    good = keypoints[:, 2] > MIN_CONF          # рисуем только надёжные суставы
    points = keypoints[:, :2].astype(int)
    for a, b in SKELETON:
        if good[a] and good[b]:
            cv2.line(frame, tuple(points[a]), tuple(points[b]), (255, 200, 0), 2)
    for j in np.flatnonzero(good):
        cv2.circle(frame, tuple(points[j]), 3, (0, 255, 255), -1)


def main():
    yolo = YOLO(YOLO_PATH)
    tcn = SimpleTCN().to(TORCH_DEVICE)
    tcn.load_state_dict(torch.load(TCN_PATH, map_location=TORCH_DEVICE))
    tcn.eval()

    cap = cv2.VideoCapture(SOURCE)
    from_file = isinstance(SOURCE, str)
    if not from_file:
        if CAMERA_SIZE is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_SIZE[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_SIZE[1])
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        # камера может не поддерживать запрошенное разрешение — печатаем фактическое
        print("Камера:", int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "x", int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fps = cap.get(cv2.CAP_PROP_FPS)

    buffers = {}
    manager = FallManager()
    probs = {}
    frame_idx = 0

    previous_time = time.perf_counter()
    display_fps = 0.0          # отдельно от fps: тот нужен для времени кадров из файла
    last_stats = time.perf_counter()

    if SHOW:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(WINDOW_NAME, *WINDOW_SIZE)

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

        now = time.perf_counter()
        dt = now - previous_time
        previous_time = now
        if dt > 0:
            display_fps = 0.9 * display_fps + 0.1 / dt if display_fps else 1 / dt

        if not SHOW and now - last_stats >= STATS_SECONDS:
            last_stats = now
            p_text = ", ".join(f"{i}: {probs[i]:.2f}" for i in sorted(probs)) or "—"
            print(f"[{time.strftime('%H:%M:%S')}] FPS {display_fps:5.1f} | t={t:6.1f} с | "
                  f"в кадре: {len(people)} | отслеживается: {len(buffers)} | p(падение) {p_text}")

        if SHOW:
            for track_id, (box, keypoints) in people.items():
                alarm = t - manager.last_alarm.get(track_id, -np.inf) < 5
                color = (0, 0, 255) if alarm else (0, 255, 0)
                label = f"{track_id}: {probs[track_id]:.2f}" if track_id in probs else f"{track_id}"
                draw_person(frame, box, keypoints, label, color)

            cv2.putText(frame, f"FPS: {display_fps:.1f}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow(WINDOW_NAME, frame)   # показываем ПОСЛЕ того, как всё нарисовано

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()