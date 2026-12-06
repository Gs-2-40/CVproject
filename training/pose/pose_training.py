"""Дообучение yolo11n-pose на падениях и лежащих людях.

Метки ставит учитель yolo26l-pose (псевдоразметка), к ним подмешивается часть COCO-pose,
чтобы ученик не забыл обычные позы. Само обучение — штатный YOLO.train().

Этапы (каждый можно запускать отдельно, результат кэшируется на диске):
    1. extract_frames  — data/pose/raw/<датасет>/ (видео и картинки) -> data/pose/frames/<датасет>/
    2. pseudo_label    — учитель (TEACHER) размечает кадры -> YOLO-pose .txt, сомнительные кадры отбрасываются
    3. add_coco        — случайная часть COCO-pose с родной разметкой
    4. split           — train/val по источнику-видео целиком (без утечки соседних кадров)
    5. write_yaml      — data.yaml для ultralytics
    6. train           — дообучение ученика
    7. evaluate        — сравнение «до/после» на val падений и на val COCO
    8. export          — OpenVINO для pipeline

Запуск из корня проекта: python -m training.pose.pose_training
"""
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

# --- Пути ---
POSE_DIR = Path("data/pose")              # всё, что создаёт этот скрипт (в .gitignore)
RAW_DIR = POSE_DIR / "raw"                # скачанные датасеты: raw/<датасет>/... (видео и/или картинки)
FRAMES_DIR = POSE_DIR / "frames"          # кадры по датасетам
LABELS_DIR = POSE_DIR / "labels"          # псевдометки: labels/<датасет>/<кадр>.txt
DATASET_DIR = POSE_DIR / "dataset"        # images/{train,val}, labels/{train,val}
DATA_YAML = DATASET_DIR / "data.yaml"

TEACHER = "yolo"                          # "yolo" или "vitpose"
TEACHER_PATH = "models/yolo26l-pose.pt"   # у vitpose — детектор людей
VITPOSE_PATH = "usyd-community/vitpose-plus-huge"
STUDENT_PATH = "models/yolo11n-pose.pt"
RUNS_DIR = "runs/pose"

# --- Кадры ---
FRAME_STEP = 5            # из видео брать каждый N-й кадр (соседние почти одинаковые)
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}

# --- Псевдоразметка ---
DETECT_CONF = 0.25        # ниже — не человек
TEACHER_CONF = 0.4        # от DETECT_CONF до TEACHER_CONF — сомнительный человек -> кадр выкидываем
KPT_CONF = 0.5            # сустав ниже порога -> видимость 0 (не учим на нём)
MIN_GOOD_KPTS = 8         # меньше надёжных суставов -> человек считается сомнительным

# --- Смешивание и разбиение ---
COCO_RATIO = 0.3          # доля кадров COCO в итоговом train
VAL_RATIO = 0.15
SEED = 0

# --- Обучение ---
IMGSZ = 640
EPOCHS = 50
BATCH = 16
LR0 = 0.001               # меньше штатного: дообучаем, а не учим с нуля
FREEZE = 10               # заморозить первые N слоёв backbone
DEVICE = 0 if torch.cuda.is_available() else "cpu"

STAGES = ["extract_frames", "pseudo_label", "add_coco", "split", "write_yaml",
          "train", "evaluate", "export"]

# COCO-17: какие суставы меняются местами при горизонтальном отражении
FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


class YoloTeacher:
    """yolo26l-pose: люди и позы одной моделью."""

    def __init__(self):
        self.model = YOLO(TEACHER_PATH)

    def predict(self, image):
        """-> (boxes (K, 4) xyxy, box_conf (K,), keypoints (K, 17, 3)) в пикселях."""
        result = self.model.predict(image, conf=DETECT_CONF, device=DEVICE, verbose=False)[0]
        return (result.boxes.xyxy.cpu().numpy(),
                result.boxes.conf.cpu().numpy(),
                result.keypoints.data.cpu().numpy())


class VitPoseTeacher:
    """Сильнее YOLO по позам: люди от yolo26l, позы по каждой рамке — ViTPose+."""

    def __init__(self):
        raise NotImplementedError

    def predict(self, image):
        """То же, что YoloTeacher.predict."""
        raise NotImplementedError


def label_image(teacher, image):
    """-> list[str] строк YOLO-pose или None, если кадр сомнительный.

    Кадр выкидывается целиком, если хоть один человек сомнительный: оставь мы кадр без него,
    ученик выучит, что такой человек — фон. Кадр без людей тоже выкидываем: в датасетах
    падений человек почти всегда есть, и пустой ответ скорее всего промах учителя."""
    boxes, box_conf, keypoints = teacher.predict(image)
    if len(boxes) == 0:
        return None

    height, width = image.shape[:2]
    lines = []
    for box, conf, kpts in zip(boxes, box_conf, keypoints):
        if conf < TEACHER_CONF or (kpts[:, 2] > KPT_CONF).sum() < MIN_GOOD_KPTS:
            return None
        lines.append(to_yolo_line(box, kpts, width, height))
    return lines


def to_yolo_line(box, keypoints, width, height):
    """Рамка (4,) xyxy + точки (17, 3) в пикселях -> строка
    "0 cx cy w h x1 y1 v1 ... x17 y17 v17", всё нормировано на 0..1.
    Ненадёжный сустав -> "0 0 0": ultralytics не считает по нему ошибку."""
    x1, y1, x2, y2 = box
    values = [(x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height]
    for x, y, conf in keypoints:
        values += [x / width, y / height, 2] if conf > KPT_CONF else [0, 0, 0]
    return "0 " + " ".join(f"{v:.6g}" for v in values)


def extract_frames():
    """RAW_DIR/<датасет>/**: видео -> каждый FRAME_STEP-й кадр, картинки -> копия.
    Результат: FRAMES_DIR/<датасет>/<группа>__<кадр>.jpg, группа — видео или папка с картинками
    (по ней потом делим train/val). Уже нарезанный датасет пропускается."""
    for dataset in sorted(p for p in RAW_DIR.iterdir() if p.is_dir()):
        out_dir = FRAMES_DIR / dataset.name
        if out_dir.exists():
            print(f"{dataset.name}: кадры уже есть — пропуск")
            continue
        out_dir.mkdir(parents=True)

        n_frames = 0
        for path in sorted(dataset.rglob("*")):
            if path.suffix.lower() in VIDEO_EXT:
                n_frames += save_video_frames(path, out_dir)
            elif path.suffix.lower() in IMAGE_EXT:
                cv2.imwrite(str(out_dir / f"{path.parent.name}__{path.stem}.jpg"), cv2.imread(str(path)))
                n_frames += 1
        print(f"{dataset.name}: {n_frames} кадров")


def save_video_frames(video, out_dir):
    """Каждый FRAME_STEP-й кадр видео -> out_dir/<видео>__<номер кадра>.jpg. -> сколько сохранено."""
    cap = cv2.VideoCapture(str(video))
    saved = index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index % FRAME_STEP == 0:
            cv2.imwrite(str(out_dir / f"{video.stem}__{index:05d}.jpg"), frame)
            saved += 1
        index += 1
    cap.release()
    return saved


def pseudo_label(teacher):
    """FRAMES_DIR/<датасет>/<кадр>.jpg -> LABELS_DIR/<датасет>/<кадр>.txt.
    Отброшенные кадры перечислены в LABELS_DIR/<датасет>/dropped.list.
    Обработанные кадры пропускаются: прерванный запуск можно продолжить.
    Поменяли пороги — удалите LABELS_DIR и запустите заново."""
    for frames_dir in sorted(p for p in FRAMES_DIR.iterdir() if p.is_dir()):
        out_dir = LABELS_DIR / frames_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        dropped_file = out_dir / "dropped.list"
        dropped = set(dropped_file.read_text().split()) if dropped_file.exists() else set()

        frames = [f for f in sorted(frames_dir.glob("*.jpg"))
                  if f.stem not in dropped and not (out_dir / f"{f.stem}.txt").exists()]
        print(f"{frames_dir.name}: осталось разметить {len(frames)} кадров", flush=True)

        with open(dropped_file, "a") as dropped_out:
            for i, frame in enumerate(frames, 1):
                lines = label_image(teacher, cv2.imread(str(frame)))
                if lines is None:
                    dropped_out.write(frame.stem + "\n")
                else:
                    (out_dir / f"{frame.stem}.txt").write_text("\n".join(lines) + "\n")
                if i % 500 == 0:
                    print(f"  {i}/{len(frames)}", flush=True)

        n_dropped = len(dropped_file.read_text().split())
        n_labeled = len(list(out_dir.glob("*.txt")))
        print(f"{frames_dir.name}: размечено {n_labeled}, отброшено {n_dropped}", flush=True)


def add_coco(n_images):
    """Скачивает n_images случайных кадров COCO-pose (train2017) вместе с родной разметкой."""
    raise NotImplementedError


def split():
    """Раскладывает кадры и метки в DATASET_DIR/{images,labels}/{train,val}.
    Кадры одного видео попадают целиком в одну часть."""
    raise NotImplementedError


def write_yaml():
    """DATA_YAML: пути, kpt_shape [17, 3], flip_idx, names {0: person}."""
    raise NotImplementedError


def train():
    """Дообучение ученика. -> путь к лучшим весам."""
    raise NotImplementedError


def evaluate(weights):
    """mAP-pose до и после на val падений и на val COCO (проверка, что не разучился)."""
    raise NotImplementedError


def export(weights):
    """OpenVINO-модель для pipeline/main.py."""
    raise NotImplementedError


def main():
    raise NotImplementedError


if __name__ == "__main__":
    main()
