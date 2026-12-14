"""Дообучение yolo11n-pose на падениях и лежащих людях.

Метки ставит учитель yolo26l-pose (псевдоразметка), к ним подмешивается часть COCO-pose,
чтобы ученик не забыл обычные позы. Само обучение — штатный YOLO.train().

Этапы (каждый можно запускать отдельно, результат кэшируется на диске):
    1. extract_frames  — data/pose/raw/<датасет>/ (видео и картинки) -> data/pose/frames/<датасет>/
    2. pseudo_label    — учитель (TEACHER) размечает кадры -> YOLO-pose .txt, сомнительные кадры отбрасываются
       recover_dropped — отброшенные кадры с ручными рамками людей: точки ставит ViTPose внутри этих рамок
    3. split           — train/val по видео целиком (без утечки соседних кадров), test — ручная разметка
    4. add_coco        — случайная часть COCO-pose с родной разметкой: в train и отдельный val_coco
    5. write_yaml      — data.yaml для ultralytics
    6. train           — дообучение ученика
    7. evaluate        — сравнение «до/после» на val падений и на val COCO
    8. export          — OpenVINO для pipeline

Запуск из корня проекта:
    python -m training.pose.pose_training                    # все этапы
    python -m training.pose.pose_training train evaluate     # только указанные
"""
import functools
import json
import os
import random
import shutil
import sys
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils import YAML

# --- Пути ---
POSE_DIR = Path("data/pose")              # всё, что создаёт этот скрипт (в .gitignore)
RAW_DIR = POSE_DIR / "raw"                # скачанные датасеты: raw/<датасет>/... (видео и/или картинки)
FRAMES_DIR = POSE_DIR / "frames"          # кадры по датасетам
TEACHER = os.environ.get("TEACHER", "yolo")   # "yolo" или "vitpose"; запуск: TEACHER=vitpose python -m ...
LABELS_DIR = POSE_DIR / ("labels" if TEACHER == "yolo" else f"labels_{TEACHER}")   # псевдометки: <датасет>/<кадр>.txt
GT_BOXES_FILE = POSE_DIR / "gt_boxes.json"   # ручные рамки людей для всех кадров (этап collect_gt_boxes)
LABELED_DIR = POSE_DIR / "labeled"        # готовая ручная разметка: labeled/<датасет>/{images,labels}
COCO_DIR = POSE_DIR / "coco"              # архив разметки COCO-pose
CAUCAFALL_ZIP = POSE_DIR / "download" / "caucafall.zip"   # исходный архив: в нём покадровая разметка fall/nofall
DATASET_DIR = POSE_DIR / "dataset"        # images/{train,val,test,val_coco}, labels/{...}
DATA_YAML = DATASET_DIR / "data.yaml"

TEACHER_PATH = "models/yolo26l-pose.pt"   # у vitpose — детектор людей
VITPOSE_PATH = "usyd-community/vitpose-plus-huge"
STUDENT_PATH = "models/yolo11n-pose.pt"   # нет файла — ultralytics скачает
RUNS_DIR = Path("runs/pose")
RUN_NAME = "finetune"
BEST_WEIGHTS = RUNS_DIR / RUN_NAME / "weights" / "best.pt"

COCO_LABELS_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels-pose.zip"
COCO_IMAGES_URL = "http://images.cocodataset.org"       # + /train2017/<id>.jpg

# --- Кадры ---
FRAME_STEP = 5            # из видео брать каждый N-й кадр (соседние почти одинаковые)
DENSE_FALL = (-0.5, 1.5)  # секунды вокруг начала падения: здесь брать каждый кадр (иначе ~4 кадра на падение)
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}

# --- Псевдоразметка ---
DETECT_CONF = 0.25        # ниже — не человек
TEACHER_CONF = 0.4        # от DETECT_CONF до TEACHER_CONF — сомнительный человек -> кадр выкидываем
KPT_CONF = 0.5            # сустав ниже порога -> видимость 0 (не учим на нём)
MIN_GOOD_KPTS = 8         # меньше надёжных суставов -> человек считается сомнительным

# --- Смешивание и разбиение ---
COCO_RATIO = 0.5          # доля кадров COCO в итоговом train (при 0.3 модель забывала обычные позы: COCO -16%)
N_COCO_VAL = 500          # кадров COCO val2017 для проверки «не разучился ли»
VAL_RATIO = 0.15
SEED = 0

# --- Обучение ---
IMGSZ = 640
EPOCHS = 50
BATCH = 16
DEGREES = 0               # поворот выключен: при ±30° (запуск 5) модель стала терять человека чаще (см. историю)
OPTIMIZER = "SGD"         # AdamW даже при lr0=3e-5 портил позы предобученной модели (проверка на 32 кадрах)
LR0 = 0.001               # в 10 раз меньше штатного SGD: дообучаем, а не учим с нуля
FREEZE = 10               # заморозить первые N слоёв backbone
DEVICE = 0 if torch.cuda.is_available() else "cpu"
TRAIN_DEVICE = list(range(torch.cuda.device_count())) or "cpu"   # все видеокарты (на Kaggle T4 x2)

# --- Проверка ---
EVAL_VIDEOS = "data/raw/cam*.mp4"   # видео команды (рядом разметка CVAT <имя>.xml): в обучении не участвовали
EVAL_STEP = 10                      # брать каждый N-й кадр видео
FALL_SECONDS = 1.0                  # «процесс падения»: столько секунд от начала каждого отрезка fall, каждый кадр

STAGES = ["extract_frames", "collect_gt_boxes", "pseudo_label", "recover_dropped", "split", "add_coco", "write_yaml",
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
    """Сильнее YOLO по позам: ViTPose+ ставит точки внутри рамок людей.
    Рамки — переданные (например, ручная разметка) или, если их нет, от yolo26l."""

    def __init__(self):
        from transformers import AutoProcessor, VitPoseForPoseEstimation   # нужен только этому учителю
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(VITPOSE_PATH)
        self.model = VitPoseForPoseEstimation.from_pretrained(VITPOSE_PATH).to(self.device).eval()
        self.detector = YoloTeacher()

    def predict(self, image, boxes=None):
        """То же, что YoloTeacher.predict; boxes (K, 4) xyxy — готовые рамки (уверенность 1)."""
        if boxes is None:
            boxes, box_conf, _ = self.detector.predict(image)
        else:
            box_conf = np.ones(len(boxes))
        if len(boxes) == 0:
            return boxes, box_conf, np.zeros((0, 17, 3))

        xywh = [[[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2 in boxes]]
        inputs = self.processor(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), boxes=xywh, return_tensors="pt")
        with torch.no_grad():
            outputs = self.model(pixel_values=inputs["pixel_values"].to(self.device),
                                 dataset_index=torch.zeros(len(boxes), dtype=torch.long, device=self.device))  # 0 — COCO
        people = self.processor.post_process_pose_estimation(outputs, boxes=xywh)[0]
        keypoints = np.array([np.column_stack([p["keypoints"].cpu().numpy(), p["scores"].cpu().numpy()])
                              for p in people])
        return np.asarray(boxes, dtype=float), box_conf, keypoints


def efpds_boxes(stem):
    """Ручные рамки людей E-FPDS для кадра <папка>__<имя> -> (K, 4) xyxy в пикселях.
    Формат файла E-FPDS: строка на человека «падение лево право верх низ»."""
    group, name = stem.split("__")
    label = next(RAW_DIR.glob(f"efpds/*/{group}/{name}.txt"))
    rows = [line.split() for line in label.read_text().splitlines() if line.strip()]
    return np.array([[float(left), float(top), float(right), float(bottom)]
                     for _, left, right, top, bottom in rows]).reshape(-1, 4)


def caucafall_boxes(stem):
    """Ручные рамки CAUCAFall для кадра <видео>__<номер> -> (K, 4) xyxy в пикселях.
    Картинка i в архиве = кадр i видео (проверено сравнением кадров); формат YOLO: «класс cx cy w h» в долях."""
    video, index = stem.split("__")
    zf, labels = caucafall_archive()
    height, width = cv2.imread(str(FRAMES_DIR / "caucafall" / f"{stem}.jpg")).shape[:2]
    rows = [[float(v) for v in line.split()[1:5]]
            for line in zf.read(labels[video][int(index)]).decode().splitlines() if line.strip()]
    return np.array([[(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height]
                     for cx, cy, w, h in rows]).reshape(-1, 4)


GT_BOXES = {"efpds": efpds_boxes, "caucafall": caucafall_boxes}   # датасеты с ручными рамками людей


def label_image(teacher, image, boxes=None):
    """-> list[str] строк YOLO-pose или None, если кадр сомнительный.

    Кадр выкидывается целиком, если хоть один человек сомнительный: оставь мы кадр без него,
    ученик выучит, что такой человек — фон. Кадр без людей тоже выкидываем: в датасетах
    падений человек почти всегда есть, и пустой ответ скорее всего промах учителя.
    boxes — готовые рамки людей (только для VitPoseTeacher)."""
    boxes, box_conf, keypoints = teacher.predict(image) if boxes is None else teacher.predict(image, boxes)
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
        starts = FALL_STARTS[dataset.name]() if dataset.name in FALL_STARTS else {}

        n_frames = 0
        for path in sorted(dataset.rglob("*")):
            if path.suffix.lower() in VIDEO_EXT:
                n_frames += save_video_frames(path, out_dir, starts.get(path.stem))
            elif path.suffix.lower() in IMAGE_EXT:
                cv2.imwrite(str(out_dir / f"{path.parent.name}__{path.stem}.jpg"), cv2.imread(str(path)))
                n_frames += 1
        print(f"{dataset.name}: {n_frames} кадров")


def save_video_frames(video, out_dir, fall_start=None):
    """Каждый FRAME_STEP-й кадр видео -> out_dir/<видео>__<номер кадра>.jpg. -> сколько сохранено.
    fall_start — кадр начала падения: в окне DENSE_FALL вокруг него сохраняется каждый кадр."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    dense = range(0)
    if fall_start is not None:
        dense = range(fall_start + round(DENSE_FALL[0] * fps), fall_start + round(DENSE_FALL[1] * fps))
    saved = index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index % FRAME_STEP == 0 or index in dense:
            cv2.imwrite(str(out_dir / f"{video.stem}__{index:05d}.jpg"), frame)
            saved += 1
        index += 1
    cap.release()
    return saved


@functools.lru_cache(maxsize=1)
def caucafall_archive():
    """Исходный архив CAUCAFall: (ZipFile, {имя видео: [.txt разметки по порядку кадров]}).
    В папке каждого видео — по .txt на кадр: «класс cx cy w h», класс 0 — nofall, 1 — fall."""
    zf = zipfile.ZipFile(CAUCAFALL_ZIP)
    names = zf.namelist()
    labels = {}
    for avi in (name for name in names if name.endswith(".avi")):
        folder = avi.rsplit("/", 1)[0] + "/"
        labels[Path(avi).stem] = sorted(name for name in names if name.startswith(folder)
                                        and name.endswith(".txt") and not name.endswith("classes.txt"))
    return zf, labels


def caucafall_fall_starts():
    """Начало падения для видео CAUCAFall: первый кадр с классом 1 (fall). -> {имя видео: номер кадра}."""
    zf, labels = caucafall_archive()
    starts = {}
    for video, txts in labels.items():
        fall = [i for i, name in enumerate(txts) if zf.read(name).split()[:1] == [b"1"]]
        if fall:
            starts[video] = fall[0]
    return starts


FALL_STARTS = {"caucafall": caucafall_fall_starts}   # датасеты, где известно начало падения


def collect_gt_boxes():
    """Ручные рамки людей для всех кадров датасетов GT_BOXES -> GT_BOXES_FILE:
    {датасет: {кадр: [[x1, y1, x2, y2], ...]}}. Нужен ViTPose там, где нет исходных архивов (Kaggle)."""
    boxes = {dataset: {frame.stem: get_boxes(frame.stem).tolist()
                       for frame in sorted((FRAMES_DIR / dataset).glob("*.jpg"))}
             for dataset, get_boxes in GT_BOXES.items()}
    GT_BOXES_FILE.write_text(json.dumps(boxes))
    print({dataset: len(frames) for dataset, frames in boxes.items()})


def pseudo_label(teacher):
    """FRAMES_DIR/<датасет>/<кадр>.jpg -> LABELS_DIR/<датасет>/<кадр>.txt.
    Отброшенные кадры перечислены в LABELS_DIR/<датасет>/dropped.list.
    Обработанные кадры пропускаются: прерванный запуск можно продолжить.
    Поменяли пороги — удалите LABELS_DIR и запустите заново.
    Учитель ViTPose берёт рамки людей из GT_BOXES_FILE, если для датасета они есть."""
    gt = json.loads(GT_BOXES_FILE.read_text()) if TEACHER == "vitpose" else {}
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
                boxes = gt.get(frames_dir.name, {}).get(frame.stem)
                boxes = None if boxes is None else np.array(boxes).reshape(-1, 4)
                lines = label_image(teacher, cv2.imread(str(frame)), boxes)
                if lines is None:
                    dropped_out.write(frame.stem + "\n")
                else:
                    (out_dir / f"{frame.stem}.txt").write_text("\n".join(lines) + "\n")
                if i % 500 == 0:
                    print(f"  {i}/{len(frames)}", flush=True)

        n_dropped = len(dropped_file.read_text().split())
        n_labeled = len(list(out_dir.glob("*.txt")))
        print(f"{frames_dir.name}: размечено {n_labeled}, отброшено {n_dropped}", flush=True)


def recover_dropped():
    """Вариант Б. Кадры из dropped.list датасетов GT_BOXES размечаются заново: рамки людей —
    ручные, точки — ViTPose внутри них. Восстановленные кадры получают обычный .txt в LABELS_DIR
    и перечисляются в recovered.list; в dropped.list остаются только неисправимые.
    Вернуть данные без варианта Б: удалить .txt из recovered.list и вернуть их в dropped.list."""
    teacher = VitPoseTeacher()
    for dataset, gt_boxes in GT_BOXES.items():
        labels_dir = LABELS_DIR / dataset
        dropped_file = labels_dir / "dropped.list"
        dropped = dropped_file.read_text().split()
        print(f"{dataset}: отброшенных кадров {len(dropped)}", flush=True)

        still_dropped = []
        with open(labels_dir / "recovered.list", "a") as recovered:
            for i, stem in enumerate(dropped, 1):
                label = labels_dir / f"{stem}.txt"
                if not label.exists():   # уже восстановлен прошлым запуском
                    image = cv2.imread(str(FRAMES_DIR / dataset / f"{stem}.jpg"))
                    lines = label_image(teacher, image, gt_boxes(stem))
                    if lines is None:
                        still_dropped.append(stem)
                        continue
                    label.write_text("\n".join(lines) + "\n")
                    recovered.write(stem + "\n")
                    recovered.flush()
                if i % 50 == 0:
                    print(f"  {i}/{len(dropped)}", flush=True)

        dropped_file.write_text("".join(f"{stem}\n" for stem in still_dropped))
        print(f"{dataset}: восстановлено {len(dropped) - len(still_dropped)}, "
              f"осталось отброшенных {len(still_dropped)}", flush=True)


def split():
    """Собирает DATASET_DIR заново:
    - train / val — псевдоразмеченные кадры; группа (видео или папка) целиком попадает в одну часть,
      в val — случайные группы, пока не наберётся VAL_RATIO кадров датасета
      (группа, с которой val превысит 1.5 * VAL_RATIO, пропускается);
    - test — ручная разметка из LABELED_DIR (любой класс -> 0: человек)."""
    shutil.rmtree(DATASET_DIR, ignore_errors=True)
    rng = random.Random(SEED)

    for labels_dir in sorted(p for p in LABELS_DIR.iterdir() if p.is_dir()):
        dataset = labels_dir.name
        labels = sorted(labels_dir.glob("*.txt"))
        group_sizes = Counter(label.stem.split("__")[0] for label in labels)
        groups = sorted(group_sizes)
        rng.shuffle(groups)

        target = VAL_RATIO * len(labels)
        val_groups, n_val = set(), 0
        for group in groups:
            if n_val + group_sizes[group] <= 1.5 * target:   # слишком большую группу пропускаем
                val_groups.add(group)
                n_val += group_sizes[group]
            if n_val >= target:
                break

        for label in labels:
            part = "val" if label.stem.split("__")[0] in val_groups else "train"
            image = FRAMES_DIR / dataset / f"{label.stem}.jpg"
            copy_pair(image, label, part, f"{dataset}__{label.stem}")
        print(f"{dataset}: train {len(labels) - n_val}, val {n_val} ({len(val_groups)} из {len(groups)} групп)")

    for dataset_dir in sorted(p for p in LABELED_DIR.iterdir() if p.is_dir()):
        n = 0
        for label in sorted((dataset_dir / "labels").glob("*.txt")):
            image = next((dataset_dir / "images").glob(f"{label.stem}.*"))
            lines = ["0" + line[line.index(" "):] for line in label.read_text().splitlines() if line.strip()]
            copy_pair(image, None, "test", f"{dataset_dir.name}__{label.stem}", lines)
            n += 1
        print(f"{dataset_dir.name}: test {n}")


def copy_pair(image, label, part, name, lines=None):
    """Картинка -> DATASET_DIR/images/<part>/<name><ext>, метка (файл или строки) -> labels/<part>/<name>.txt."""
    for kind in ("images", "labels"):
        (DATASET_DIR / kind / part).mkdir(parents=True, exist_ok=True)
    shutil.copy(image, DATASET_DIR / "images" / part / f"{name}{image.suffix}")
    label_out = DATASET_DIR / "labels" / part / f"{name}.txt"
    if lines is None:
        shutil.copy(label, label_out)
    else:
        label_out.write_text("\n".join(lines) + "\n")


def add_coco():
    """Добавляет COCO-pose с родной разметкой:
    - в train — столько кадров train2017, чтобы COCO составил COCO_RATIO итогового train;
    - в val_coco — N_COCO_VAL кадров val2017 (только для evaluate).
    Запускать после split: размер train берётся из него."""
    COCO_DIR.mkdir(parents=True, exist_ok=True)
    archive = COCO_DIR / "coco2017labels-pose.zip"
    if not archive.exists():
        print("Скачиваю разметку COCO-pose...")
        urllib.request.urlretrieve(COCO_LABELS_URL, archive)

    n_train = sum(not p.name.startswith("coco__") for p in (DATASET_DIR / "images" / "train").iterdir())
    n_coco = round(n_train * COCO_RATIO / (1 - COCO_RATIO))

    with zipfile.ZipFile(archive) as zf:
        for coco_split, part, n in (("train2017", "train", n_coco), ("val2017", "val_coco", N_COCO_VAL)):
            rng = random.Random(SEED)   # свой на каждую часть: val_coco не меняется от размера train
            names = sorted(name for name in zf.namelist()
                           if name.startswith(f"coco-pose/labels/{coco_split}/") and name.endswith(".txt"))
            labels = {name: zf.read(name) for name in rng.sample(names, n)}   # zipfile не читать из потоков
            for kind in ("images", "labels"):
                (DATASET_DIR / kind / part).mkdir(parents=True, exist_ok=True)

            def fetch(name):
                image_id = Path(name).stem
                (DATASET_DIR / "labels" / part / f"coco__{image_id}.txt").write_bytes(labels[name])
                urllib.request.urlretrieve(f"{COCO_IMAGES_URL}/{coco_split}/{image_id}.jpg",
                                           DATASET_DIR / "images" / part / f"coco__{image_id}.jpg")

            print(f"COCO {coco_split}: качаю {n} кадров -> {part}", flush=True)
            with ThreadPoolExecutor(16) as pool:
                list(pool.map(fetch, labels))


def write_yaml():
    """DATA_YAML для ultralytics. Путь относительный: работает при запуске из корня проекта
    на любой машине (на Kaggle тоже)."""
    data = {
        "path": str(DATASET_DIR),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "kpt_shape": [17, 3],
        "flip_idx": FLIP_IDX,
        "names": {0: "person"},
    }
    YAML.save(DATA_YAML, data)


def train():
    """Дообучение ученика. Лучшие веса -> BEST_WEIGHTS."""
    model = YOLO(STUDENT_PATH)
    model.train(
        data=str(DATA_YAML),
        imgsz=IMGSZ,
        epochs=EPOCHS,
        batch=BATCH,
        optimizer=OPTIMIZER,  # при "auto" ultralytics игнорирует lr0
        lr0=LR0,
        freeze=FREEZE,
        degrees=DEGREES,
        device=TRAIN_DEVICE,
        project=str(RUNS_DIR.resolve()),   # относительный путь ultralytics вкладывает в runs/<task>/
        name=RUN_NAME,
        exist_ok=True,
        seed=SEED,
    )


def evaluate(weights):
    """Сравнение «до» (STUDENT_PATH) и «после» (weights):
    1. mAP на val (метки учителя), test (ручная разметка лежащих), val_coco (ручная, обычные позы);
    2. на видео EVAL_VIDEOS — доля кадров, где найден человек, и отличие точек от учителя.
    Таблица печатается и сохраняется рядом с папкой весов: evaluate.txt."""
    models = {"до": YOLO(STUDENT_PATH), "после": YOLO(weights)}
    lines = []
    for part in ("val", "test", "val_coco"):
        for name, model in models.items():
            r = model.val(data=str(part_yaml(part)), imgsz=IMGSZ, batch=BATCH, device=DEVICE,
                          plots=False, verbose=False)
            lines.append(f"{part:9} {name:6} box mAP50 {r.box.map50:.3f} | "
                         f"pose mAP50 {r.pose.map50:.3f} | pose mAP50-95 {r.pose.map:.3f}")
    lines += video_metrics(models)

    report = "\n".join(lines)
    print(report)
    (Path(weights).parent.parent / "evaluate.txt").write_text(report + "\n")


def part_yaml(part):
    """Копия DATA_YAML, где val — указанная часть датасета (ultralytics проверяет по val)."""
    data = YAML.load(DATA_YAML)
    data["val"] = f"images/{part}"
    path = DATASET_DIR / f"{part}.yaml"
    YAML.save(path, data)
    return path


def video_metrics(models):
    """Видео EVAL_VIDEOS, две проверки:
    - «видео»: каждый EVAL_STEP-й кадр, где учитель уверенно видит человека; для каждой модели —
      в скольких из них нашла человека и медианная ошибка точек относительно учителя
      (в % диагонали рамки учителя; сравниваются суставы, надёжные у обоих);
    - «падение»: каждый кадр первых FALL_SECONDS секунд каждого отрезка fall из разметки CVAT.
      Человек там точно есть, поэтому «найден» считается без учителя (сам учитель — отдельной строкой),
      ошибка точек — по кадрам, где учитель уверен."""
    teacher = YoloTeacher()
    rows = {"видео": {name: [0, []] for name in models}, "падение": {name: [0, []] for name in ["учитель", *models]}}
    n_frames = {"видео": 0, "падение": 0}

    for video in sorted(Path().glob(EVAL_VIDEOS)):
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS)
        fall = {f for start in fall_starts(video.with_suffix(".xml")) for f in range(start, start + round(FALL_SECONDS * fps))}
        index = -1
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            index += 1
            check = "падение" if index in fall else "видео" if index % EVAL_STEP == 0 else None
            if check is None:
                continue

            boxes, box_conf, keypoints = teacher.predict(frame)
            confident = len(boxes) > 0 and box_conf.max() >= TEACHER_CONF
            if check == "видео" and not confident:
                continue
            n_frames[check] += 1
            if check == "падение" and len(boxes):
                rows[check]["учитель"][0] += 1
            if not confident:
                ref = None
            else:
                ref_box, ref_kpts = boxes[box_conf.argmax()], keypoints[box_conf.argmax()]
                ref = (ref_box, ref_kpts, np.hypot(*(ref_box[2:] - ref_box[:2])))

            for name, model in models.items():
                result = model.predict(frame, conf=DETECT_CONF, device=DEVICE, verbose=False)[0]
                if len(result.boxes) == 0:
                    continue
                rows[check][name][0] += 1
                if ref is not None:
                    rows[check][name][1].append(keypoint_error(result, *ref))
        cap.release()

    lines = []
    for check, results in rows.items():
        for name, (found, errors) in results.items():
            errors = [e for e in errors if e is not None]
            error = f"{np.median(errors) * 100:.1f}%" if errors else "—"
            lines.append(f"{check:9} {name:7} человек найден {found}/{n_frames[check]} | "
                         f"ошибка точек от учителя: медиана {error} диагонали")
    return lines


def keypoint_error(result, ref_box, ref_kpts, diagonal):
    """Средняя ошибка точек человека из result, ближайшего по центру к ref_box, в долях diagonal.
    None — нет суставов, надёжных и у модели, и у учителя."""
    boxes = result.boxes.xyxy.cpu().numpy()
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    ref_center = (ref_box[:2] + ref_box[2:]) / 2
    kpts = result.keypoints.data.cpu().numpy()[np.argmin(np.hypot(*(centers - ref_center).T))]
    both = (ref_kpts[:, 2] > KPT_CONF) & (kpts[:, 2] > KPT_CONF)
    if not both.any():
        return None
    return np.hypot(*(kpts[both, :2] - ref_kpts[both, :2]).T).mean() / diagonal


def fall_starts(xml):
    """Кадры, с которых начинается каждый отрезок метки fall в разметке CVAT (CVAT for images 1.1)."""
    root = ET.parse(xml).getroot()
    fall = sorted(int(image.get("id")) for image in root.iter("image")
                  if any(tag.get("label") == "fall" for tag in image.iter("tag")))
    return [frame for i, frame in enumerate(fall) if i == 0 or fall[i - 1] != frame - 1]


def export(weights):
    """OpenVINO-модель для pipeline/main.py."""
    raise NotImplementedError


def main():
    stages = sys.argv[1:] or STAGES
    unknown = [stage for stage in stages if stage not in STAGES]
    if unknown:
        sys.exit(f"Неизвестные этапы: {unknown}. Есть: {STAGES}")

    teachers = {"yolo": YoloTeacher, "vitpose": VitPoseTeacher}
    actions = {
        "extract_frames": extract_frames,
        "collect_gt_boxes": collect_gt_boxes,
        "pseudo_label": lambda: pseudo_label(teachers[TEACHER]()),
        "recover_dropped": recover_dropped,
        "split": split,
        "add_coco": add_coco,
        "write_yaml": write_yaml,
        "train": train,
        "evaluate": lambda: evaluate(BEST_WEIGHTS),
        "export": lambda: export(BEST_WEIGHTS),
    }
    for stage in STAGES:                  # всегда в правильном порядке
        if stage in stages:
            print(f"=== {stage} ===", flush=True)
            actions[stage]()


if __name__ == "__main__":
    main()
