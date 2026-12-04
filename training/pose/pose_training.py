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

from ultralytics import YOLO

# --- Пути ---
POSE_DIR = Path("data/pose")              # всё, что создаёт этот скрипт (в .gitignore)
RAW_DIR = POSE_DIR / "raw"                # скачанные датасеты: raw/<датасет>/... (видео и/или картинки)
FRAMES_DIR = POSE_DIR / "frames"          # кадры по датасетам
DATASET_DIR = POSE_DIR / "dataset"        # images/{train,val}, labels/{train,val}
DATA_YAML = DATASET_DIR / "data.yaml"

TEACHER = "yolo"                          # "yolo" или "vitpose"
TEACHER_PATH = "models/yolo26l-pose.pt"   # у vitpose — детектор людей
VITPOSE_PATH = "usyd-community/vitpose-plus-huge"
STUDENT_PATH = "models/yolo11n-pose.pt"
RUNS_DIR = "runs/pose"

# --- Кадры ---
FRAME_STEP = 5            # из видео брать каждый N-й кадр (соседние почти одинаковые)

# --- Псевдоразметка ---
TEACHER_CONF = 0.5        # минимальная уверенность детекции человека у учителя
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
DEVICE = 0                # 0 — первая видеокарта, "cpu" — процессор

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
        raise NotImplementedError


class VitPoseTeacher:
    """Сильнее YOLO по позам: люди от yolo26l, позы по каждой рамке — ViTPose+."""

    def __init__(self):
        raise NotImplementedError

    def predict(self, image):
        """То же, что YoloTeacher.predict."""
        raise NotImplementedError


def label_image(teacher, image):
    """-> list[str] строк YOLO-pose или None, если кадр сомнительный (фильтры по порогам выше)."""
    raise NotImplementedError


def to_yolo_line(box, keypoints, width, height):
    """Рамка (4,) xyxy + точки (17, 3) в пикселях -> строка
    "0 cx cy w h x1 y1 v1 ... x17 y17 v17", всё нормировано на 0..1."""
    raise NotImplementedError


def extract_frames():
    """RAW_DIR/<датасет>/**: видео -> каждый FRAME_STEP-й кадр, картинки -> копия.
    Результат: FRAMES_DIR/<датасет>/<видео>__<кадр>.jpg (по префиксу видео потом делим train/val)."""
    raise NotImplementedError


def pseudo_label(teacher):
    """Для каждого кадра в FRAMES_DIR пишет .txt рядом; сомнительные кадры — в список отброшенных."""
    raise NotImplementedError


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
