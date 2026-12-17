# QyranEye: AI fall detection in drone video

QyranEye watches drone video and raises an alarm when a person falls and stays down, so rescuers check that spot
first. The system only points to candidates: a person always makes the final decision. Student project of team
QyranLabs for the Conrad Challenge 2026–2027 (Innovation Stage) and INFOMATRIX-ASIA 2027, section "AI Solutions".
Status: working prototype.

## The problem

- After a search flight, rescuers watch long drone videos by eye. A small person on the ground is easy to miss.
- A fall followed by lying still is the moment that matters: the person may be injured or unconscious.
- Most fall detection systems are built for CCTV or phone video. In drone video, people are small and seen from above.

## How it works

```
video (1080p) ─► YOLO26s: find people
  ─► BoT-SORT: one ID per person, corrected for drone motion (CameraAwareBotSort)
  ─► posture in each frame: box shape; body keypoints from YOLO26n-pose on an enlarged crop
     (people ≥ 80 px, tilted view); optional: our own posture classifier pose_cls.pt; 0.5 s smoothing
  ─► fall_logic.py: fast drop (shoulders ≥ 1.2 body heights/s) → FALL? → lies still 4 s → FALL alarm
                    lay down and lies still 8 s without an alarm → CHECK for the operator
  ─► video with boxes + CSV files
```

| State | When | Box |
|---|---|---|
| UP | standing or walking | green |
| FALL? | went down fast, waiting 4 s | yellow |
| **FALL** | after FALL?, lay still for 4 s | red; row in `<name>_events.csv` |
| LYING | lying, but no fall was seen (lay down slowly or was already lying) | blue |
| LYING + CHECK | lying still for 8 s after lying down, with no alarm (slow fall? lost consciousness?) | blue + CHECK; row in `<name>_checks.csv` |

Without keypoints, a fast drop means the box turns from standing to lying shape in under 0.75 s. Before a FALL alarm
the system checks that the person was really seen lying (at least 70 % of all frames of those 4 s) and does not move.
All thresholds are in `config.yaml`, with comments (in Russian). What is AI and what is our own code:

| Part | What it is | Made by |
|---|---|---|
| Person detector | AI: YOLO26s neural network, pre-trained, used as is | Ultralytics |
| Body keypoints | AI: YOLO26n-pose neural network, pre-trained, run on our enlarged crops | Ultralytics |
| Tracker | BoT-SORT tracking with optical-flow camera-motion correction (no re-ID network) | Ultralytics; subclass `CameraAwareBotSort` is ours |
| Posture classifier (optional) | AI: YOLO26n-cls fine-tuned on person crops from Okutama-Action (`pose_cls.pt`, `pose_cls_v2.pt`) | trained by us (`tools/train_pose.py`) |
| Fall logic | rules and a state machine, no neural network (`fall_logic.py`, class `FallMonitor`) | us |
| Everything else | pipeline (`video_pipeline.py`), apps (`main.py`, `web/`, `demo/`), tests and evaluation | us |

## Quick start

```bash
python3 -m venv .venv                              # Python 3.14, see Dependencies
.venv/bin/pip install -r requirements.txt
.venv/bin/python main.py video.mp4 --view oblique  # command-line tool; camera tilted 45–60°
.venv/bin/python main.py videos/ --view nadir      # camera straight down; every video in the folder
.venv/bin/python web/app.py                        # local web app, opens http://127.0.0.1:8080
.venv/bin/python web/app.py --port 8081 --no-browser
```

`--view` is required (`oblique`, `nadir`, or `auto` = guess, unreliable with 1–2 people). `main.py` writes to
`results/`: `<name>_fall.mp4` (video with boxes and states), `<name>_events.csv` (FALL alarms) and `<name>_checks.csv`
(CHECK signals). `--config config_tiles.yaml` cuts each frame into tiles for very small people.

The web app runs the same pipeline with the same `config.yaml`: upload a video, then see the annotated video, a
timeline of states and a card with a picture for each FALL alarm and CHECK signal, and download the CSV files. It works
offline on a laptop (the YOLO models are downloaded once, on the first run); uploads and results stay in `web/runs/`.
On Apple Silicon both tools use the GPU (`device: mps` in `config.yaml`); on other computers Ultralytics uses the CPU.

**Online demo** (no installation): https://zhangir954--qyraneye-ui.us-east.modal.run, the Gradio app `demo/app.py`
deployed on Modal by `demo/modal_app.py` (free cloud CPU). Videos up to 30 s, about 1–5 minutes each. After 10 minutes
without visitors it sleeps (about 30–60 s to wake up). Project website (English): https://qyraneye.space.

## Dependencies

- Python 3.14 (our environment; `requirements.txt` pins its versions). The cloud demo runs on Python 3.12.
- `requirements.txt`: `ultralytics` 8.4.172 (YOLO models, trackers), `torch` 2.14.1, `torchvision` 0.29.1,
  `opencv-python` 5.0.0.93, `numpy` 2.5.3, `PyYAML` 6.0.3, `lap` 0.5.13 (tracker matching), `flask` 3.1.3 (web app).
- Online demo only (not in `requirements.txt`): `gradio`, and `modal` to deploy it.
- `ffmpeg`: the online demo needs it; the web app uses it only if OpenCV wrote MPEG-4, not H.264; `main.py` does not.
- Models: Ultralytics downloads `yolo26s.pt` and `yolo26n-pose.pt` on the first run; `pose_cls*.pt` are in the repo.

## How we test it

- `tests/test_fall_logic.py`: synthetic scenarios for the fall logic (fall, slow lying down, fall and get up, ID
  change, bag nearby, drone drift, box at the frame edge, and more); no video, runs in seconds. Now: 61 scenarios,
  59 pass. The two failing ones are known limits: N4 (from straight above, a very wide step looks like lying) and
  SIT3 (sitting with legs out, no keypoints, looks like a fall).
- `eval/report.py --md docs/report.md`: all main numbers in one command, by replaying recorded inputs of the fall
  logic (`eval_results/`, made by `eval/record_inputs.py`, not in git).
- `eval/evaluate.py okutama_lying` (also `heldout`, `untouched`, `val`): the full pipeline on labelled Okutama-Action
  drone videos (the dataset is not in git).

**Results** from `docs/report.md` (`eval/report.py`, version `425cebd`) and `docs/pitch_facts.md`. These are
development results: the same videos were used to build and tune the system. So far there is only one real fall
video (a man falls in the snow, from Mixkit). Okutama-Action has no falls: there we check "lying" and false alarms.

| Okutama-Action | People found | Correct status (found) | Correct status (all labelled) | Lying people shown as lying* | False "lying"** | FALL alarms |
|---|---|---|---|---|---|---|
| 4 clips with lying people | 87.2 % | 87.4 % | 76.3 % | 64.8 % | 7.7 % | 0 |
| 11 test clips | 85.7 % | 86.8 % | 74.4 % | 64.8 % | 7.8 % | 0 |
| 7 validation videos | 78.4 % | 86.4 % | 67.8 % | 17.8 % | 8.9 % | 0 |

Found: IoU ≥ 0.2 with the labelled box. Correct status: LYING / FALL? / FALL for lying people, UP for everyone else.
\* LYING, FALL? or FALL, out of all labelled lying people. \*\* LYING, FALL? or FALL for people who are not lying.

Known events: the real fall in the snow video (16.5–22.0 s) gives an alarm at 21.04 s. No alarm, as expected, when the
same man stumbles and gets up (0.0–9.0 s), in NOMAD Actor042 and Actor099 (people lie down on purpose), in NOMAD
Actor035 from 27.027 s (squats, then lies down) and in 55 MOD20 clips from above (dancing, skateboarding, fights; no
falls followed by lying still). CHECK on Okutama: 4 signals, all 4 on people labelled as lying. Shoulder speed in body
heights per second: falls 1.5 and 2.3 (both in the snow video), lying down 0.83–0.84, squatting 0.92, walking ≤ 0.85.
Hard cases: very small people (< 80 px), the straight-down view, people hidden in grass. Lying down fast on purpose
looks like a fall.

## Repository map

- `main.py`: command-line tool, one video or a folder.
- `video_pipeline.py`: pipeline: detector, tracker (`CameraAwareBotSort`), keypoints on crops, drawing, video and CSV.
- `fall_logic.py`: fall logic (`FallMonitor`): posture rules, smoothing, states, alarms; no neural networks.
- `config.yaml`: all thresholds and switches, with comments.
- `config_tiles.yaml`: only the changes from `config.yaml` that cut frames into tiles (for very small people).
- `web/`: local web app (Flask): `app.py` and `templates/index.html`.
- `demo/`: online demo: Gradio `app.py`, Modal `modal_app.py`, examples, Hugging Face build, an older demo page.
- `eval/`: evaluation: `report.py` (all numbers), `evaluate.py` (Okutama), record/replay of inputs, `fall_recall.py`.
- `tests/`: synthetic scenario tests of the fall logic.
- `tools/`: Okutama labels and clips, training crops, training the posture classifier and the detector.
- `docs/`: last report, pitch facts, filming plan, data split, legal notes, Infomatrix documentation, a review paper.
- `site/`: English project website (https://qyraneye.space, Cloudflare Pages).
- `fimi/`: `labels.csv`, the label template for our own filming with a FIMI X8 SE drone (videos are not in git).

## Data and licences

- **Okutama-Action** (http://okutama-action.org/, M. Barekatain et al., CVPR Workshops 2017): **CC BY-NC-SA 3.0**,
  non-commercial use only, with credit. Our fine-tuned detector (`runs/detect/det_zoom`, not switched on) is trained
  on it; commercial use needs the authors' permission or retraining on our own data.
- **NOMAD** (A. M. Russell Bernal et al., WACV 2024): **CC BY 4.0**. We use Actor042, Actor099 and 31 s of Actor035.
- **MOD20** (55 clips from above): only for testing, not in git, not published. Its licence still has to be checked.
- **CHAD**: frames of one fall video are shown in `docs/` and `site/`. Commercial use only with the authors' permission.
- **Mixkit** (the snow fall video) and **Pexels** (a person lying in a field): free licences.
- **Ultralytics YOLO26** models and trackers: **AGPL-3.0**. Review paper in `docs/papers/`: E. Alam et al., arXiv
  2207.10952 (CC BY 4.0).
- Videos, datasets and results (`drone videos/`, `okutama_*`, `results*/`, `runs/`, `eval_results/`) are not in git.
- **QyranEye's own code** is under **AGPL-3.0** (file `LICENSE`), the same licence as Ultralytics YOLO, which it uses.
  The data and pictures above keep their own licences.

## Team

QyranLabs: Yertugan, Zhangir, Nadir.

---

**Русская версия ниже / Russian version below.**

# QyranEye — детекция падений людей на видео с дрона

Система смотрит записанное видео с дрона (FIMI X8 SE, 4K, высота 5–20 м, камера под углом
или строго вниз), находит людей, следит за каждым и поднимает тревогу **FALL**, если человек
быстро перешёл из положения «стоит» в «лежит» и лежит дольше 4 секунд. Результат — видео
с рамками и CSV со временем тревог. Всё работает локально на MacBook (Apple Silicon), без интернета.

## Как это работает

```
видео ──► уменьшение до 1080p ──► YOLO26s (люди) ──► BoT-SORT (номер каждого человека,
          с поправкой на движение дрона) ──► ракурс (под углом / сверху) ──► поза в кадре
          (стоит / переход / лежит; под углом у крупных людей — по точкам тела) ──► сглаживание 0.5 с ──► логика падения ──► видео + CSV
```

Логика падения (`fall_logic.py`) для каждого человека:

| Состояние | Когда | Рамка |
|---|---|---|
| UP | стоит или идёт | зелёная |
| FALL? | быстро оказался на земле (есть точки тела — плечи сдвинулись относительно ног ≥ 1.2 роста/с; нет — переход за ≈ 1–2 с) | жёлтая |
| **FALL** | после FALL? лежит 4 с, лежит сейчас и не перемещается | **красная, событие в `<имя>_events.csv`** |
| LYING | лежит, но падения не было (лёг медленно или уже лежал) | синяя |
| LYING + **CHECK** | лежит и не двигается 10 с, а тревоги нет (мог упасть медленно или потерять сознание) | синяя, надпись CHECK, строка в `<имя>_checks.csv` |

Перед тревогой система проверяет, что человек правда лежал и не двигался (иначе это человек, который
встал и пошёл, или сумка, которую несут) — тогда FALL? отменяется. И что его **правда видели**: лежащим
не меньше 70 % всех кадров этих 4 секунд (кадры, где его не было видно, не считаются), а с нынешним номером —
хотя бы 2 с. CHECK — не тревога о падении, а просьба к оператору посмотреть: решает человек.

Поза определяется правилами по форме рамки и точкам тела. Под углом: стоящий — узкая высокая рамка,
  лежащий — широкая (рамка, у которой ширина/высота ≤ 0.8, «лежит» не считается). Сверху: стоящий — компактное «пятно», лежащий — вытянутая полоса.
Каждый человек сравнивается с ним же самим, пока он стоял.
**Под углом у людей от 80 пикселей** вместо рамки работают точки тела (`crop_keypoints`): человека вырезаем, увеличиваем
до 384 px и ищем плечи, бёдра, щиколотки (YOLO26n-pose). Так «присел» и «лежит» различаются. Сверху и для мелких людей
точки не помогают, там остаётся рамка. (Нейросеть позы по картинке человека пробовали и удалили — см. «Результаты».)

## Установка

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Модели (`yolo26s.pt` — детектор, `yolo26n-pose.pt` — точки тела) Ultralytics скачает сам при первом запуске.

> Если `source .venv/bin/activate` не работает (окружение переносили из другой папки) —
> запускайте напрямую `.venv/bin/python ...` или пересоздайте окружение командами выше.

## Запуск

```bash
.venv/bin/python main.py видео.mp4 --view oblique   # камера под углом (45–60°)
.venv/bin/python main.py папка/ --view nadir        # камера строго вниз; все видео в папке по очереди
.venv/bin/python main.py видео.mp4 --view auto      # угадать ракурс (ненадёжно, если людей 1–2)
.venv/bin/python main.py видео.mp4 --view oblique --config другой.yaml
```

Результат в `results/`: `<имя>_fall.mp4` (рамки, состояния, ракурс) и `<имя>_events.csv`
(время начала падения, время тревоги, кадр, координаты рамки, скорость, доля «лежит», размер исходного видео).

**Экран оператора** — одна страница со всеми тревогами и сигналами CHECK: кадр до падения, кадр тревоги, человек
крупно, кнопка «смотреть видео с этого места». Открыть `results/operator.html` в браузере:

```bash
.venv/bin/python tools/operator_page.py            # results/ -> results/operator.html
```
GPS на странице пока нет: неизвестно, пишет ли FIMI X8 SE телеметрию в файл рядом с видео (проверить после съёмки).

Скорость на MacBook Air: ~11–20 кадров/с для видео 1080p (минута видео ≈ 1.5–3 минуты обработки).
Длинные обработки запускайте с подключённой зарядкой и открытой крышкой
(`caffeinate -i .venv/bin/python main.py ...` не даёт Mac уснуть от бездействия).

## Веб-демо (загрузить видео в браузере)

```bash
.venv/bin/pip install flask
.venv/bin/python web/app.py          # откроется http://127.0.0.1:8080
```

Загружаете видео, выбираете ракурс (под углом / строго сверху / угадать) — и видите размеченное видео,
шкалу времени (сколько людей в каком состоянии), карточки тревог FALL и сигналов CHECK с кадром
и ссылки на CSV. Внутри — тот же `process_video` с тем же `config.yaml`, что у `main.py`:
`web/app.py` ничего не меняет в логике и порогах, только показывает результат.
Загрузки и результаты — в `web/runs/` (в git не хранятся). Одно видео обрабатывается за раз.

## Настройки (`config.yaml`)

Все пороги — в `config.yaml`, у каждого комментарий «что это и почему такое значение».
Главные переключатели:

| Параметр | Значение | Что делает |
|---|---|---|
| `model` | `yolo26s.pt` | детектор людей |
| `tracker` | `botsort` | трекер с поправкой на движение дрона (`bytetrack` — без неё) |
| `camera_view` | `auto` | ракурс по форме людей в начале видео; меньше 3 человек — `oblique` и предупреждение. Надёжнее задать `--view` |
| `crop_keypoints` | `true` | точки тела у крупных людей под углом (`false` — только рамка) |
| `fall_speed_min` | `1.2` | с какой скорости (ростов в секунду) это падение, а не «лёг сам» |
| `lying_alarm_s` | `4.0` | сколько секунд лежать после падения до тревоги |
| `fall_transition_s` | `0.75` | насколько быстрым должен быть переход, чтобы считаться падением |

## Проверка

### 0. Все главные числа одной командой (10–40 секунд)

```bash
.venv/bin/python eval/report.py --md docs/report.md
```

Прогоняет текущие `fall_logic.py` и `config.yaml` по записанным входам всех роликов (Okutama, NOMAD, снег, MOD20)
и печатает таблицы ниже, а в конце — «Все проверки пройдены» или что именно не так (в том числе если каких-то
записей нет). **Числа в этом README берутся
только отсюда** (последний отчёт: [docs/report.md](docs/report.md)). Нужны записанные входы и точки тела
в `eval_results/` (их делает `eval/record_inputs.py`; в git не хранятся).

### 1. Синтетические тесты логики (секунды)

```bash
.venv/bin/python tests/test_fall_logic.py
```

60 придуманных сценариев (падение, медленно лёг, упал и встал, смена номера человека,
сумка рядом, дрон плывёт, рамка у края кадра, сидит и т.д.). Печатает OK / FAIL и ИТОГ.
Известное ограничение — тест **N4**: при съёмке сверху очень широкий шаг на месте
похож на «лежит» по форме рамки.

### 2. Проверка на видео с разметкой Okutama-Action (минуты)

```bash
.venv/bin/python eval/evaluate.py okutama_lying     # 4 ролика с лежащими людьми, ~10 мин
.venv/bin/python eval/evaluate.py heldout           # 3 ролика, ~8 мин
.venv/bin/python eval/evaluate.py untouched         # 4 ролика, ~17 мин
.venv/bin/python eval/evaluate.py val               # 7 проверочных видео обучающей части, ~25 мин
.venv/bin/python eval/evaluate.py okutama_lying --config другой.yaml   # сравнить настройки
```

Печатает: сколько размеченных людей система нашла, у скольких правильный статус,
сколько ложных «лежит» и ложных тревог. Наборы описаны в `eval/sets/*.csv`; для них нужны
папки `drone videos/`, `okutama_lying/` и `okutama_train/` (см. «Данные» ниже).

Для подбора порогов без повторного запуска детектора: `eval/record_inputs.py` записывает,
что получает логика (вместе с точками тела), а `eval/replay.py` прогоняет только логику с любыми настройками
(инструкции — в начале файлов).

## Результаты на Okutama

**Было → стало на одних и тех же 4 роликах** (`okutama_lying`; начальная версия измерялась только на них):

| | Начало проекта (yolo26n-pose) | Сейчас (настройки по умолчанию) |
|---|---|---|
| Людей найдено | 12 % | **87 %** |
| Правильный статус у найденных | 56 % | **87 %** |
| Правильный статус у всех размеченных | 7 % | **76 %** |
| Ложные тревоги FALL | 0 (почти никого не находила) | **0** |

**Сейчас на всех 11 роликах:** найдено 86 %, правильный статус у найденных 86.8 %,
у всех размеченных 74.4 %, ложных тревог FALL 0; на 7 проверочных видео ложных тревог тоже 0.
Ракурс каждого ролика — тот, что выбрал при записи авто-ракурс; для ясных роликов он совпадает с видимым глазами
(числа из `eval/report.py`).

**Нейросеть позы — пробовали и удалили** (11 роликов; сети обучались на Okutama, код и веса — в истории git):

| Режим | Правильный статус у найденных | Лежащие с LYING* | Ложные «лежит»** | Ложные тревоги |
|---|---|---|---|---|
| **geometry** (по умолчанию, с точками тела) | 86.8 % | **64.8 %** | 7.8 % | **0** |
| classifier (сеть v1, порог 0.3) | 89.4 % | 58.8 % | 8.3 % | 3 |
| hybrid (правила + сеть v2) | **90.4 %** | 25.5 % | **0.8 %** | **0** |

\* от всех размеченных лежащих, включая ненайденных; FALL? и FALL тоже засчитаны.
\*\* LYING, FALL? и FALL у не лежащих людей.

Честно: заранее записанное правило на 7 проверочных видео выбрало `classifier`; оставили правила (`geometry`)
**с учётом тестовых роликов**, так что это не независимый выбор. Для спасения важнее находить лежащих, а hybrid
прятал 3 из 4.

**Правило «рамка должна быть и сама по себе широкой»** (порог 0.8, тот же `aspect_abs_upright_max`).
На ролике NOMAD (Actor035, 10 м) очень узкий стоя человек присел, рамка выросла в 1.8 раза, и была ложная
тревога. Теперь «лежит» — это выросла в 1.8 раза **и** ширина/высота больше 0.8. Было → стало:

| | Было | Стало |
|---|---|---|
| NOMAD Actor035 (присел, потом лёг; падения нет) | ложная тревога | тревоги нет, LYING |
| Снег (Mixkit): споткнулся, 5 с на четвереньках, встал сам | тревога на 6.1 с | тревога на 6.2 с |
| Ложные «лежит», 11 тестовых роликов | 12.7 % | 10.0 % |
| Правильный статус у найденных, 11 тестовых роликов | 81.9 % | 84.4 % |
| Лежащие с LYING, 11 тестовых роликов | 67.2 % | 67.2 % |
| Лежащие с LYING, 7 проверочных видео | 19.2 % | 18.7 % |
| Ложные тревоги на Okutama | 0 | 0 |

Порог выбран на этих же роликах (пробовали 0.7–1.1; от 0.9 терялась тревога в снегу на 6 с; позже выяснилось, что это не потеря сознания, а человек споткнулся и встал), поэтому это
«цифры разработки».

**Правило «лежащий, который идёт, не лежит»** (новых порогов нет). LYING снимался, только если
человек «стоит» 2 с подряд. При ходьбе рамка то шире, то уже, и LYING мог держаться долго (NOMAD Actor099 — 14 с).
А пока LYING не снят, новое падение система не видит. Теперь LYING снимается и тогда, когда 2 с подряд поза
переходная **и** скорость больше 0.5 длины тела в секунду. Тревогу FALL это правило не снимает. Было → стало:

| | Было | Стало |
|---|---|---|
| Ложные «лежит», 11 тестовых роликов | 10.0 % | 9.1 % |
| Правильный статус у найденных, 11 тестовых роликов | 84.4 % | 85.3 % |
| Лежащие с LYING, 11 тестовых роликов | 67.2 % | 67.2 % |
| Ложные «лежит», 7 проверочных видео | 8.4 % | 8.1 % |
| NOMAD Actor099: LYING держится после подъёма | 14 с | 4 с |
| Тревоги на всех записях | — | те же |

Ошибка найдена на NOMAD, поэтому NOMAD здесь не независимая проверка.

**Точки тела, скорость падения и ожидание 4 с (последнее изменение).** Рамка не отличала «присел» от «лежит», поэтому
«лёг сам» давало тревогу, а настоящее падение в снегу не успевало (ролик кончался через 4.6 с). Было → стало:

| | Было (рамка, 5 с) | Стало |
|---|---|---|
| Снег, 17-я с: **рухнул и лежит** | тревоги нет | **тревога на 21.0 с** |
| Снег, 1-я с: споткнулся, встал сам | ложная тревога | нет |
| NOMAD Actor042 и Actor099: легли сами | 2 ложные тревоги | нет |
| Правильный статус у найденных, 11 роликов | 85.3 % | 85.5 % |
| Лежащие с LYING, 11 роликов | 67.2 % | 67.1 % |
| Ложные «лежит», 11 роликов | 9.1 % | 9.0 % |
| Лежащие с LYING, 7 проверочных видео | 18.7 % | 17.8 % |
| Ложные «лежит», 7 проверочных видео | 8.1 % | 8.6 % |
| Ложные тревоги на Okutama | 0 | 0 |

Скорость плеч относительно щиколоток (ростов в секунду): упал 1.5 и 2.3; присел 0.92; лёг сам 0.83 и 0.84; идёт до 0.85.
Пороги 1.0, 1.2 и 1.4 дают те же тревоги. **Это не доказательство:** падений два, из одного ролика, снятого почти с земли,
а 4 с выбраны по нему же. Независимая проверка — съёмка по `docs/shooting_plan.md`.

**Тревога только про того, кого видели, и сигнал CHECK (26.11.2026).** После исправлений `395edaf` на проверочном
видео 2.2.9 появилась ложная тревога: двое несли стол, дрон быстро летел, человек (57 px, без точек тела) трижды
сменил номер, и тревога пришла в первом же кадре четвёртого номера. За 4 с ожидания его видели лежащим 24 кадра
из ~60 — правило считало долю только среди увиденных кадров (24 из 24). Теперь нужно и то и другое:
видели лежащим ≥ 70 % **всех** кадров последних 4 с, и нынешний номер виден ≥ 2 с (`recover_s`, новых чисел нет;
через 8 с после падения возраст номера не важен, чтобы частая смена номера не теряла тревогу).
Каждое из двух условий по отдельности снимает эту тревогу. Было → стало:

| | Было (`395edaf`) | Стало |
|---|---|---|
| Ложные тревоги, 7 проверочных видео | 1 (2.2.9) | **0** |
| Настоящее падение в снегу | тревога на 21.04 с | тревога на 21.04 с (видели 51 кадр из нужных 35) |
| 11 тестовых роликов: верный статус / лежащие / ложные «лежит» / тревоги | 86.8 / 64.8 / 7.8 % / 0 | без изменений |
| MOD20 (55 роликов), NOMAD | 0 тревог | 0 тревог |

Сначала «видели лежащим» копилось с начала падения без ограничения по времени: того, кого видно урывками, тревога
не снималась, а только откладывалась (тест W5: виден 40 % кадров, номер меняется каждую секунду — тревога на 11.7 с
про номер, которому 0.34 с). Теперь окно скользящее, последние 4 с; в W5 тревоги нет. Правило стало только строже,
поэтому ложных тревог прибавиться не может. Падение в снегу: за 4 с до тревоги его видели во всех кадрах, тревога
та же; на видео после этой правки ещё не перепроверено (`eval/report.py`).

Новый сигнал **CHECK** («лежит без движения 10 с», не тревога): на Okutama 4 сигнала, **все 4 на размеченных лежащих**,
на NOMAD, MOD20 и снеге — 0. При 5 с были бы ещё сигналы на сидящих и идущих, при 20 с — только 2 из 4. 10 с выбраны
по этим же данным, поэтому это тоже «цифры разработки».

**NOMAD, два новых ролика целиком, до точек тела** (Actor042 и Actor099, 10 м, 2 минуты; пороги на них не подбирались, кроме правила про ходьбу):

| Режим | Тревог, когда человек лёг (из 2) | Ложных тревог |
|---|---|---|
| **правила (geometry)** | **2** | 0 |
| нейросеть позы (hybrid / classifier, удалена) | 0 | 0 |

Люди там **легли сами** (быстро), а не упали: для системы это выглядит так же, как падение. Сети обучены на Okutama и на этой
съёмке лежащих почти не узнают. Правило с порогом 0.8 здесь ничего не изменило.

**Авто-ракурс «мало людей — под углом».** Из 11 роликов Okutama ракурс сменился у одного (1.1.8, там один человек, снято сверху):
85.5 → 85.1 % верных у найденных, ложные «лежит» 9.0 → 9.3 %, лежащие 67.1 % без изменений. С `--view nadir` для него — прежние числа.

**Ограничения (важно для защиты):**

* В Okutama **нет падений** — проверены только ложные тревоги и распознавание «лежит».
  Сколько настоящих падений ловит система, покажут только свои съёмки с постановочными падениями.
* Падение с потерей движения с верной тревогой у нас **одно** (снег, Mixkit), и по нему же выбрано ожидание 4 с.
* Если человек упал и его почти не видно (ушёл за край кадра, закрыт), тревога ждёт, пока его увидят лежащим
  ~3 с (70 % от 4 с), — приходит позже, но не теряется (тест W2). Если его так и не увидят — тревоги не будет.
  Если трекер часто меняет лежащему номер, тревога приходит не позже 8 с после падения (тест W4).
* Пока такая тревога ждёт, её всё ещё может отменить проверка «лежал и не двигался» (например, рядом прошёл
  помощник и рамки слились); тогда остаётся LYING и через 10 с — сигнал CHECK.
* CHECK проверен только на 4 лежащих людях Okutama; медленных падений с потерей сознания в данных нет.
* У мелких людей (меньше 80 px) и сверху точек тела нет: там рамка по-прежнему путает «присел» и «лежит».
* Точки тела считаются у всех крупных людей в каждом анализируемом кадре: около 20–80 мс на человека в экономном режиме.
* **Ракурс по форме рамок надёжно не определить** (лежащий под углом похож на стоящего, снятого сверху). На 22 роликах, начатых с
  разных секунд: если людей меньше 3, раньше ошибка под углом была в 22 случаях из 132, сейчас в 2; зато сверху 29 из 88 вместо 23
  (отрезки одного ролика похожи, это не независимые случаи). Ошибка «под углом принято за сверху» опаснее: 8 ложных тревог и пропуск
  падения; обратная ошибка тревог не добавляет, но лежащих находит 18 % вместо 71 %. **Поэтому при съёмке всегда задавайте `--view`.**
* Очень быстро лёг сам — для системы то же, что упал.
* Ползущий человек может получить UP вместо LYING (видно на искусственном примере); тревогу FALL это не снимает.
* За травой и кустами люди почти не видны (NOMAD, видно хотя бы половину человека): найдено 4 из 20 спрятавшихся лёжа
  и 19 из 65 спрятавшихся иначе.
* Присевший или наклонившийся человек может на несколько секунд получить LYING или FALL? (Actor035, Actor099).
* **Лежащий человек строго сверху, которого не видели стоящим** — слабое место: на 4 роликах с дрона
  (Pexels) он в двух всё время UP, в третьем 68 % UP и 32 % LYING, в четвёртом почти всё время «?».
  Нейросети позы на них тоже отвечают «стоит».
* Все 11 тестовых роликов Okutama уже использовались при разработке — цифры выше
  «цифры разработки», а не независимая проверка.
* Плохо: съёмка сверху людей, которые всё время что-то несут/толкают (ложные «лежит» до ~20 %),
  ролики с тенями и трибунами (детектор находит ~половину людей), падение строго вдоль линии
  взгляда камеры.

## Детектор и высота съёмки

`eval/detect_by_size.py` — только детектор, без трекера и логики: каждый 45-й кадр 11 роликов Okutama (436 кадров,
1980 размеченных людей), доля найденных (IoU ≥ 0.2, уверенность 0.25) по размеру человека в кадре 1080p и ракурсу.
Ракурс ролика — по форме размеченных рамок (сверху человек почти квадратный). 26.11.2026:

| | людей | как сейчас (1080p) | куски 2×2 на 1080p | imgsz 2560 | 4K, куски 2×2 | 4K, куски 3×3 |
|---|---|---|---|---|---|---|
| < 45 px | 362 | 62 % | 62 % | 58 % | 63 % | 63 % |
| 45–60 px | 654 | 76 % | 77 % | 76 % | 78 % | 77 % |
| ≥ 60 px | 964 | 89 % | 87 % | 89 % | 87 % | 87 % |
| **под углом** | 1276 | **89 %** | 89 % | 91 % | 90 % | 89 % |
| **сверху** | 704 | **62 %** | 61 % | 58 % | 60 % | 60 % |
| сверху, < 45 px | 175 | 49 % | 46 % | 35 % | 44 % | 47 % |
| лежащие, < 60 px | 32 | 53 % | 69 % | 62 % | 75 % | 69 % |
| лишние рамки на кадр | | 0.64 | 0.43 | 0.58 | 0.39 | 0.42 |
| секунд на кадр | | 0.08 | 0.17 | 0.15 | 0.35 | 0.34 |

Вывод: **с высоты теряем людей из-за ракурса «сверху», а не из-за разрешения.** Под углом детектор находит 89 %,
сверху — 62 %, и ни куски, ни 4K это не меняют: YOLO обучен на людях, снятых сбоку, человек сверху для него —
незнакомая форма (на 1.1.9 он не видит человека 25 px, зато принимает за человека тень прожектора). Куски
немного помогают с мелкими лежащими (53 → 69–75 %, но это 32 рамки из нескольких роликов) и вдвое уменьшают
лишние рамки, ценой в 2–4 раза более медленного детектора. Чтобы поднять «сверху», детектор нужно дообучить на
съёмке с дрона сверху. Разметка Okutama свободная (рамка больше человека), поэтому для мелких людей числа занижены
одинаково для всех вариантов.

Дообучение детектора на обучающей части Okutama (нужна папка `okutama_train/`, 5.3 ГБ; тестовые ролики в обучение
не попадают, проверочные — те же 7 видео, что у нейросети позы):

```bash
.venv/bin/python tools/make_det_dataset.py okutama_train okutama_train/det_dataset
.venv/bin/python tools/train_det.py okutama_train/det_dataset/data.yaml          # ~25 мин на эпоху, до 15 эпох
.venv/bin/python eval/detect_by_size.py --variants base --model runs/detect/det_okutama/weights/best.pt
```

Рамки Okutama свободнее рамок обычного YOLO, а правила позы подбирались под обычный YOLO: прежде чем ставить
дообученный детектор в `config.yaml`, прогнать `tests/` и `eval/evaluate.py`.

**Итог дообучения (декабрь 2026).** Детектор `runs/detect/det_zoom/weights/best.pt`: yolo26s, первые 10 слоёв заморожены,
Okutama + SARD (Roboflow, CC BY 4.0) + увеличенные вырезки SARD (крупные люди; `tools/make_zoom_crops.py`,
`tools/train_det.py --freeze 10`). Только детектор (`eval/detect_by_size.py`, 1980 человек Okutama):

| | обычный yolo26s | дообученный |
|---|---|---|
| найдено людей, все | 80 % | 93 % |
| сверху | 62 % | 92 % |
| лежащие | 79 % | 97 % |
| SARD (тест) | 61 % | 85 % |
| крупные люди (вырезки) | 59 % | 79 % |
| секунд на кадр | 0.10 | 0.09 |

Вся система (`eval/report.py`, 84 ролика записаны заново для каждого варианта; «помощник» — обычный yolo26s
запускается только на кадрах, где крупный человек (≥ 80 px) пропал или его рамка уменьшилась вдвое):

| | обычный | дообученный | дообученный + помощник |
|---|---|---|---|
| найдено людей, 11 тестовых роликов | 86 % | 94 % | 94 % |
| ложные «лежит», 11 тестовых | 7.8 % | 5.7 % | 5.5 % |
| тревога на падении в снег (21 с) | есть | **нет** | есть |
| ложные тревоги | 0 | 1 | 1 |

Ложная тревога (Okutama 2.1.4): человек ложится на подстилку за ~0.7 с — для системы это как падение.
**В `config.yaml` пока обычный детектор**: людей дообученный находит лучше, но падений больше не ловит, а «лёг сам»
путает с падением чаще (на синтетике ниже). Конфиги вариантов — `eval_results/det_ft/config_*.yaml`.

### Падение или лёг сам: синтетическая проверка

Настоящих падений с дрона в открытых данных нет, поэтому — синтетические ролики OmniFall/WanFall (сгенерированы
нейросетью, CC BY-NC 4.0; улица, камера высоко, взрослые; 5 с). Это имитация, не съёмка с дрона.

```bash
.venv/bin/python eval/synthetic_falls.py config.yaml eval_results/syn_old
.venv/bin/python eval/probe_fall_signals.py config.yaml eval_results/syn_old/inputs/oblique сигналы.csv
```

Под углом отмечено «упал» (FALL? или FALL): обычный детектор — падения 32 из 90, «лёг сам» 10 из 84;
дообученный + помощник — 30 из 90 и 17 из 84. Сверху форма рамки не отличает стоящего от лежащего.
Пробовали (декабрь 2026, не включено):
- скорость по точкам тела не считалась в 71 из 113 переходов (человек слишком мало стоит в 5-секундном ролике,
  рост «стоя» не запоминается); рост из рамки как замена: падения 24–31 из 90, «лёг сам» 8–9 из 84 (порог 1.2 / 1.0) —
  размен, а не выигрыш;
- скорость опускания верха рамки: падения 13 из 27, «лёг сам» 2 из 17 — слабо.

Вывод: на синтетике сигналы перекрываются; нужна своя съёмка (docs/shooting_plan.md, раздел 0 — телефон с балкона).

## Данные и лицензия

* **Okutama-Action** — http://okutama-action.org/ (обучающая часть: кадры 1280×720, 5.3 ГБ;
  тестовая: видео 4K). Лицензия **CC BY-NC-SA 3.0**: только некоммерческое использование,
  с указанием авторов. Дообученный детектор (`runs/detect/det_zoom`) обучен и на этих данных — для коммерческого
  использования нужно согласие авторов или переобучение на своих данных.
  Статья: M. Barekatain et al., *Okutama-Action: An Aerial View Video Dataset for Concurrent
  Human Action Detection*, CVPR Workshops 2017.
* **NOMAD** (A. M. Russell Bernal et al., *NOMAD: A Natural, Occluded, Multi-scale Aerial Dataset, for Emergency
  Response Scenarios*, WACV 2024; 100 человек, 10–90 м) — лицензия CC BY 4.0. Использованы ролики
  Actor042, Actor099 и кусок Actor035 (31 с); в git не хранятся.
* Модели YOLO — Ultralytics (AGPL-3.0).
* Большие данные и результаты (`drone videos/`, `okutama_*`, `results*/`, `runs/`) в git не хранятся.
* Код QyranEye — под лицензией **AGPL-3.0** (файл `LICENSE`), как и Ultralytics YOLO, на котором он работает.
  Данные и картинки из списка выше — под своими лицензиями.

## Онлайн-демо (для жюри)

* Сайт: https://conrad-qyran.pages.dev (позже https://qyraneye.space) — примеры обработанных видео.
* Проверить своё видео: https://zhangir954--qyraneye-ui.us-east.modal.run — тот же конвейер на облачном CPU (Modal,
  бесплатные кредиты), видео до 30 с, 1–5 минут; после 10 минут без посетителей засыпает (~30 с на пробуждение).
* Файлы: `demo/app.py` (Gradio, тот же `video_pipeline.py` + `fall_logic.py`), `demo/modal_app.py` (облако),
  `demo/make_examples.py` (готовые примеры), `demo/site/` (страница для Cloudflare Pages; видео примеров в git не хранятся).
* Локально: `.venv/bin/python demo/app.py` → http://127.0.0.1:7860. Обновить облако: `.venv/bin/modal deploy demo/modal_app.py`
  (после проверки: облако сейчас работает на версии 425cebd). `demo/build_space.py` — для Hugging Face (нужен PRO).

## Команда

QyranLabs — три человека: Ертуган, Жангир, Надир.

## Как работаем вдвоём

1. Перед работой: `git pull`. Новая работа — в своей ветке (`git switch -c имя`), в `main` — через pull request.
2. Перед отправкой: `tests/test_fall_logic.py` и `eval/report.py --md docs/report.md` — оба без ошибок,
   новый отчёт — в том же коммите, что и изменение.
3. Числа в README и в сообщении коммита — только из `eval/report.py`, с номером версии.
4. Изменения `fall_logic.py` и `config.yaml` — только после согласия второго участника.

## Структура

```
main.py              запуск: файл или папка с видео
video_pipeline.py    детектор, трекер, точки тела на вырезках, видео и CSV
fall_logic.py        логика «стоит / лежит / упал / тревога» (без нейросетей и OpenCV)
config.yaml          все пороги и переключатели
config_tiles.yaml    отличия от config.yaml: нарезка кадра на куски (для очень мелких людей)
tests/               синтетические тесты логики
eval/                проверка на видео с разметкой, запись/повтор, report.py (все числа), fall_recall.py (своя съёмка),
                     synthetic_falls.py и probe_fall_signals.py (синтетика OmniFall), record_all.py (перезапись входов)
docs/                план съёмки, деление данных (data_split.md), последний отчёт (report.md)
tools/               чтение разметки Okutama, набор и обучение детектора, operator_page.py (экран оператора),
                     blender_*.py (стенд синтетических роликов Blender)
web/                 веб-демо: app.py (Flask) + templates/index.html
```
