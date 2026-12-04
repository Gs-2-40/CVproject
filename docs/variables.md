# Техническая шпаргалка: переменные

### Формат точек скелета
Везде, где встречается массив `(..., 17, 3)`:
- 17 суставов в порядке COCO: 0 нос, 1 л. глаз, 2 п. глаз, 3 л. ухо, 4 п. ухо, 5 л. плечо, 6 п. плечо, 7 л. локоть, 8 п. локоть, 9 л. запястье, 10 п. запястье, 11 л. бедро, 12 п. бедро, 13 л. колено, 14 п. колено, 15 л. щиколотка, 16 п. щиколотка.
- 3 числа на сустав: `x`, `y` — пиксели исходного кадра (начало в левом верхнем углу, `y` растёт вниз); `conf` — уверенность YOLO, от 0 до 1.
- Сустав считается **надёжным**, если `x`, `y` не NaN и `conf > MIN_CONF`.
- Человек не найден в кадре: `x = y = NaN`, `conf = 0`.
- Точка заполнена интерполяцией: `x`, `y` вычислены, `conf = 0`.

### Файл `data/processed/<имя>.npz` (создаёт training/tcn/preprocess.py)
- `keypoints` — `float32`, `(N, 17, 3)`, N — число кадров видео. **Сырые** точки одного человека, без интерполяции.
- `labels` — `int8`, `(N,)`: метка каждого кадра, `0` — no_fall, `1` — fall.
- `fps` — `float`: кадров в секунду (по OpenCV).

### training/tcn/preprocess.py
- `DEVICE` — `0` (первая видеокарта) или `"cpu"`: на чём работает YOLO.
- `SHOW` — `bool`: показывать ли кадры со скелетами при обработке (нужен экран).
- `LABELS` — `dict[str, int]`: имя тега в CVAT → номер класса (`{"no_fall": 0, "fall": 1}`).
- `model` — YOLO Pose из `models/yolo26l-pose_int8_openvino_model` (как получить — README, «Установка»).
- `prev_box` — `ndarray (4,)`, `[x1, y1, x2, y2]` в пикселях: рамка выбранного человека в прошлом кадре; `None` до первой детекции.
- `select_person(boxes, confidences, prev_box, min_iou=0.1)` → `int`: индекс детекции того же человека, что в прошлом кадре (наибольшее IoU с `prev_box`); если пересечения нет — самой уверенной. `boxes` — `(K, 4)`, `confidences` — `(K,)`.
- `pose_extractor(frame, prev_box)` → `(keypoints, box)`: `keypoints` — `(17, 3)` или `None`, если людей нет; `box` — рамка выбранного человека (или старый `prev_box`).
- `load_labels(xml)` → `int8 (N,)` или `None`, если разметка непригодна (не ровно один тег на кадр, неизвестная метка, пропуски кадров, Frame Step в CVAT).
- `missing` — `(17, 3)`: строка «человек не найден» (NaN, conf 0).
- `process_video(video, force=False)` — `video`: `Path` к .mp4, рядом должен лежать .xml с тем же именем. Пропускает видео, если .npz новее .xml; `force=True` — пересобрать.

### core/pose_utils.py (общая обработка для обучения и main.py)
- `MAX_GAP = 5` — кадров: дыры длиннее не интерполируются.
- `MIN_CONF = 0.3` — порог надёжности сустава.
- `WINDOW_SECONDS = 3.0` — длина окна в секундах (единственное место, где она задаётся).
- `WINDOW_FRAMES = 30` — кадров во входе TCN после пересэмплирования.
- `MARGIN = 6` — кадров перед окном, которые `MyDataset` берёт для интерполяции начала окна.
- `interpolate_keypoints(keypoints)` — `(N, 17, 3)` → `(N, 17, 3)`: линейно заполняет дыры ≤ `MAX_GAP` кадров между надёжными точками; заполненным ставит `conf = 0`.
- `resample_keypoints(keypoints, times)` — `(n, 17, 3)` и `times` `(n,)` (секунды, по возрастанию) → `(30, 17, 3)` с равным шагом по времени; `conf` берётся у ближайшего по времени кадра; может содержать NaN.
- `normalize_keypoints(X)` — `(30, 17, 3)` → `(30, 17, 3)` без NaN. `x, y = (пиксели − center) / scale`, где опорный кадр — последний, в котором ≥ 5 надёжных суставов; `center` — среднее его надёжных точек, `scale` — бо́льшая сторона их рамки в пикселях. `conf` не меняется. NaN → 0.
- `window_from_interpolated(keypoints, times)` — уже интерполированные кадры → вход TCN `(30, 17, 3)`: берёт кадры за последние `WINDOW_SECONDS`, пересэмплирует, нормирует.
- `make_window(keypoints, times)` — то же для сырых кадров (сначала `interpolate_keypoints`). Используется в `MyDataset`.

### training/tcn/dataset.py
- `MyDataset(stride=5, ambiguous_seconds=0.5, in_memory=True)`:
  - `stride` — кадров между началами соседних окон;
  - `ambiguous_seconds` — окна, где метка сменилась в последние столько секунд, пропускаются;
  - `in_memory` — `True`: все точки в памяти (~200 байт на кадр); `False`: читать .npz на каждое окно.
- `files` — `list[Path]`: все .npz из `data/processed`, по алфавиту; номер в списке = `video_idx`.
- `keypoints` — `list[ndarray (N_i, 17, 3)]`: сырые точки каждого видео (только при `in_memory=True`).
- `fps` — `list[float]`: fps каждого видео.
- `index` — `list[tuple]`: одна запись `(video_idx, start, end, label)` на окно; окно — кадры `[start, end)` этого видео, `label` (0/1) — метка кадра `end − 1`.
- `class_counts` — `list[[no_fall, fall]]`: число окон каждого класса по видео.
- `window_counts` — `list[int]`: число окон по видео.
- `offsets` — `ndarray (n_videos + 1,)`: окна видео `i` имеют индексы `offsets[i] … offsets[i+1] − 1`.
- `dataset[i]` → `(X, y)`: `X` — `torch.float32 (30, 17, 3)`, `y` — `torch.long`, 0 или 1. В батче `X` — `(B, 30, 17, 3)`; `SimpleTCN` сам переводит его в `(B, 51, 30)`.
- `choose_val_videos(class_counts, val_ratio=0.2, n_trials=20000, seed=0)` → `set[int]`: номера видео для валидации (видео целиком, доля каждого класса ≈ `val_ratio`).
- `split_dataset(dataset, val_ratio=0.2)` → `(train, val)`: два `Subset`.

### pipeline/main.py
- `SOURCE` — `int` (номер веб-камеры, обычно 0) или `str` (путь к видео). Для видеофайла время кадра = номер кадра / fps, для камеры — реальное.
- `SHOW` — `bool`: показывать окно с рамками.
- `YOLO_PATH`, `TCN_PATH` — пути к весам YOLO Pose и TCN.
- `TRACKER` — путь к конфигу трекера (`"trackers/deepocsort_byte.yaml"`).
- `DET_CONF` — минимальная уверенность детекции человека (как в preprocess.py).
- `LOST_FRAMES` — кадров подряд без детекции, после которых буфер человека удаляется (= `track_buffer` ByteTrack).
- `FALL_THRESHOLD` — порог вероятности падения (0…1).
- `ALARM_SECONDS` — сколько секунд подряд вероятность должна быть выше порога для тревоги.
- `COOLDOWN_SECONDS` — пауза между тревогами по одному человеку.
- `YOLO_DEVICE` / `TORCH_DEVICE` — устройство для YOLO (`0` / `"cpu"`) и для TCN (`torch.device`).
- `MISSING` — `(17, 3)`: строка «человек не найден».
- `track_people(yolo, frame)` → `dict[int, (box, keypoints)]`: ID трека → рамка `(4,)` `[x1, y1, x2, y2]` в пикселях и точки `(17, 3)`.
- `PersonBuffer` — кадры одного человека:
  - `times` — `deque[float]`: время кадров в секундах;
  - `keypoints` — `deque[ndarray (17, 3)]`: точки, дыры уже заполнены по мере поступления кадров;
  - хранятся кадры за последние `WINDOW_SECONDS` + 1 кадр до окна;
  - `missed` — `int`: кадров подряд без детекции;
  - `n_frames` — `int`: сколько кадров добавлено за всё время (сквозной номер кадра);
  - `anchor` — список из 17 элементов: для каждого сустава `None` или `(номер кадра, x, y)` последней надёжной точки;
  - `ready()` — `True`, когда окно покрыто целиком;
  - `window()` — вход TCN `(30, 17, 3)`.
- `FallManager`:
  - `above_since` — `dict[int, float]`: ID → время, с которого вероятность непрерывно выше порога;
  - `last_alarm` — `dict[int, float]`: ID → время последней тревоги;
  - `update(track_id, t, p_fall)` → `True`, если нужно поднять тревогу.
- `buffers` — `dict[int, PersonBuffer]`: ID → буфер.
- `probs` — `dict[int, float]`: ID → последняя вероятность падения.
- `t` — `float`: время текущего кадра в секундах.
- `ready` — `list[int]`: ID, для которых окно готово.
- `X` — `torch.float32 (B, 30, 17, 3)`, `p` — `ndarray (B,)`: окна и вероятности падения для `ready`.