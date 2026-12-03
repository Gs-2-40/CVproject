import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

DEVICE = 0 if torch.cuda.is_available() else "cpu"
print("YOLO:", f"GPU {torch.cuda.get_device_name(0)}" if DEVICE == 0 else "CPU")
SHOW = True      # True — смотреть скелеты (только на машине с экраном)
LABELS = {"no_fall": 0, "fall": 1}
model = YOLO("models/yolo26l-pose_int8_openvino_model")

def show(results):
    cv2.imshow("YOLO Pose", results[0].plot())
    cv2.waitKey(1)

def box_iou(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (area(box) + area(boxes) - inter + 1e-9)


def select_person(boxes, confidences, prev_box, min_iou=0.1):
    if prev_box is not None:
        iou = box_iou(prev_box, boxes)
        best = int(np.argmax(iou))
        if iou[best] >= min_iou:
            return best
    return int(np.argmax(confidences))


def pose_extractor(frame, prev_box):
    global SHOW
    results = model.predict(frame, verbose=False, conf=0.15, device=DEVICE)
    try:
        if SHOW:
            show(results)
    except Exception as e:  # noqa: BLE001
        SHOW = False
        raise ValueError("ГЛУПЕЕЕЦ!!! ПОМЕНЯЙ SHOW, тебе не нужен вывод видеофрагментов!")
    result = results[0]
    if len(result.boxes) == 0:
        return None, prev_box

    boxes = result.boxes.xyxy.cpu().numpy()
    confidences = result.boxes.conf.cpu().numpy()
    idx = select_person(boxes, confidences, prev_box)

    return result.keypoints.data.cpu().numpy()[idx], boxes[idx]

def frame_ranges(frames):
    """[3, 4, 5, 9] -> "3–5, 9" """
    ranges, start = [], None
    for i, f in enumerate(frames):
        if start is None:
           start = f
        if i + 1 == len(frames) or frames[i + 1] != f + 1:
            ranges.append(f"{start}–{f}" if f > start else f"{start}")
            start = None
    return ", ".join(ranges)

def load_labels(xml):
    if not xml.is_file():
        print(f"Нет разметки {xml.name}")
        return None

    root = ET.parse(xml).getroot()

    frame_filter = root.findtext(".//meta//frame_filter", default="").strip()
    if frame_filter:
        print(f"{xml.name}: в задаче CVAT задан frame_filter='{frame_filter}', "
              f"номера кадров не совпадут с видео — пропуск")
        return None

    images = root.findall("image")
    if not images:
        print(f"{xml.name}: нет ни одного <image> "
              f"(экспорт должен быть в формате 'CVAT for images 1.1') — пропуск")
        return None

    size = root.findtext(".//meta//size")
    n_frames = int(size) if size else max(int(image.get("id")) for image in images) + 1

    labels = np.zeros(n_frames, dtype=np.int8)        # по умолчанию no_fall
    tagged = np.zeros(n_frames, dtype=bool)

    for image in images:
        frame_id = int(image.get("id"))
        if not 0 <= frame_id < n_frames:
            print(f"{xml.name}: кадр {frame_id} вне диапазона 0–{n_frames - 1} — пропуск")
            return None

        tags = [tag.get("label") for tag in image.findall("tag")]
        if not tags:
            continue
        if len(tags) > 1:
            print(f"{xml.name}: кадр {frame_id} имеет {len(tags)} тегов "
                  f"{tags} (нужен ровно 1) — пропуск")
            return None
        if tags[0] not in LABELS:
            print(f"{xml.name}: неизвестная метка '{tags[0]}' на кадре {frame_id} — пропуск")
            return None
        labels[frame_id] = LABELS[tags[0]]
        tagged[frame_id] = True
    untagged = np.flatnonzero(~tagged)
    if len(untagged):
        print(f"[!] {xml.name}: {len(untagged)} кадров без тега считаются no_fall: "
              f"{frame_ranges(untagged.tolist())}")

        fall = np.flatnonzero(labels == 1)
        if len(fall):
            inside = untagged[(untagged > fall[0]) & (untagged < fall[-1])]
            if len(inside):
                print(f"[!] {xml.name}: из них внутри падения (между кадрами fall): "
                      f"{frame_ranges(inside.tolist())} — проверьте разметку")

    return labels

def process_video(video, force=False):
    print(video.name)
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)
    output = processed_dir / f"{video.stem}.npz"
    xml = video.with_suffix(".xml")

    labels = load_labels(xml)
    if labels is None:
        return

    # пересобираем, если разметку перевыгрузили из CVAT после обработки
    if output.exists() and not force and output.stat().st_mtime > xml.stat().st_mtime:
        print(f"Видео {video.name} уже обработано")
        return

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"Не удалось открыть {video.name}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 5 <= fps <= 120:
        print(f"{video.name}: подозрительный fps={fps} — пропуск")
        cap.release()
        return

    expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if abs(expected - len(labels)) > 2:
        print(f"{video.name}: в видео ~{expected} кадров, в разметке {len(labels)} — пропуск")
        cap.release()
        return

    missing = np.full((17, 3), np.nan, dtype=np.float32)
    missing[:, 2] = 0

    keypoints = []
    prev_box = None
    while True:
        success, frame = cap.read()
        if not success:
            break
        result, prev_box = pose_extractor(frame, prev_box)
        keypoints.append(missing if result is None else result)
    cap.release()

    if len(keypoints) != len(labels):
        print(f"{video.name}: прочитано {len(keypoints)} кадров, в разметке {len(labels)} — пропуск")
        return

    keypoints = np.asarray(keypoints, dtype=np.float32)
    np.savez_compressed(
        output,
        keypoints=keypoints,
        labels=labels,
        fps=fps,
    )
    print(f"Видео {video.name} обработано: no_fall={int((labels == 0).sum())}, fall={int((labels == 1).sum())}")

if __name__ == "__main__":
    raw_dir = Path("data/raw")

    videos = sorted(raw_dir.glob("*.mp4"))

    for video in videos:
        process_video(video)