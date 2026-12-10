"""
Логика «упал ли человек» — без нейросетей и без OpenCV, только геометрия и время.

На вход каждый анализируемый кадр получает список людей от трекера:
    (track_id, рамка (x1, y1, x2, y2), точки тела или None)
и время кадра в секундах видео.

Для каждого человека (track_id) хранится своя история (класс Track).
Решение принимается в три шага:

  0. РАКУРС КАМЕРЫ (один раз на видео, метод _decide_view): под углом (oblique)
     или строго сверху (nadir). Если в конфиге auto — через 5 с после появления
     первого человека, каждый человек голосует своей медианой ширина/высота:
     сверху стоящие люди — «пятна» (~1), под углом — узкие высокие рамки (~0.5).
     Пока ракурс не ясен, выводов не делаем.
  1. ПОЗА В ЭТОМ КАДРЕ -> одна из зон UP / MID / DOWN (функция classify), по форме рамки
     и точкам тела. (Режимы с нейросетью позы проиграли этим правилам и удалены, см. README.)
     ПОД УГЛОМ:
       - если человек крупный и видны плечи и бёдра: угол туловища к вертикали кадра;
       - иначе: насколько рамка стала «шире», чем была у этого же человека стоя;
       - пока эталона нет: абсолютное отношение ширина/высота.
     СВЕРХУ:
       - вытянутость рамки (длинная сторона / короткая, направление не важно)
         и рост длинной стороны по сравнению с этим же человеком стоя;
       - пока эталона нет: только вытянутость.
  2. СГЛАЖИВАНИЕ: зона по большинству голосов за vote_window_s (чтобы один
     шумный кадр не считался падением). Кадры, где позу не понять (рамка у края кадра),
     не голосуют; если позу не понять за всё окно — зона None, и автомат
     ждёт: ни падения, ни тревоги, пока человека снова не будет видно.
  3. КОНЕЧНЫЙ АВТОМАТ (метод _step):
       UP --(перешёл в DOWN быстро)--------------------> FALL?  (жёлтый)
           «быстро»: есть точки тела — плечи сдвинулись относительно щиколоток со скоростью
           >= fall_speed_min ростов в секунду; точек нет — переход короче fall_transition_s
       UP --(перешёл в DOWN медленнее)----------------> LYING  (просто лёг, без тревоги)
       FALL? --(через lying_alarm_s: ВИДЕЛИ лежащим >= alarm_down_share всех кадров этого времени, лежит сейчас
                и не перемещается быстрее still_speed_max)--> FALL (красный, событие в CSV)
       FALL? --(через lying_alarm_s: лежал мало или перемещается)--> отмена (UP или LYING)
       FALL?/FALL/LYING --(стоит recover_s подряд)----> UP
       LYING --(видели лежащим и неподвижным lying_check_s, 8 с)--> сигнал CHECK оператору (лёг сам — быстро или медленно)
       FALL? --(видели лежащим и неподвижным still_check_s)--> сигнал CHECK оператору (не тревога, отдельный CSV):
           человек мог упасть медленно или лечь и потерять сознание — пусть посмотрит человек
       FALL? --(still_check_s без решения: видели урывками)---------> CHECK (reason partly)
       FALL? --(лежал >= lost_seen_min_s и пропал дольше inherit_s, номер не перешёл)--> CHECK (reason lost)
       FALL? --(сверху, nadir_fall_as_check: true — вместо тревоги)-----> CHECK (reason nadir)
       LYING --(recover_s подряд стоит или идёт: поза переходная и скорость > still_speed_max)--> UP
  Дрон летит, снижается или приближает: прошлые положения и размеры людей пересчитываются
  по сдвигу и масштабу кадра (warp), чтобы скорость, эталон «стоя» и перенос истории на новый
  номер человека (_inherit) не сбивались.
"""

import math
from collections import Counter, deque
from dataclasses import dataclass, field
from statistics import median

# Номера точек тела в формате COCO (их выдаёт YOLO pose)
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, L_ANKLE, R_ANKLE = 5, 6, 11, 12, 15, 16

# Зоны позы в одном кадре
UP, MID, DOWN = "UP", "MID", "DOWN"

# Состояния человека
UNKNOWN = "?"        # ещё мало данных
UPRIGHT = "UP"       # стоит / идёт
FALLING = "FALL?"    # быстро перешёл в горизонталь, ждём lying_alarm_s
FALLEN = "FALL"      # тревога
LYING = "LYING"      # лежит, но падения не было (лёг медленно или уже лежал)

# Ракурс камеры
OBLIQUE = "oblique"  # под углом (45–60°)
NADIR = "nadir"      # строго вниз (~90°)


def torso_angle(kpts, kp_conf):
    """Угол туловища к «верху» кадра в градусах (0 = стоит прямо, 90 = лежит поперёк,
    180 = вниз головой в кадре). None, если плечо и бедро одной стороны не видны.

    Вектор идёт от середины бёдер к середине плеч. Знак важен: у стоящего человека
    плечи в кадре ВЫШЕ бёдер при любом наклоне камеры дрона. Если плечи ниже бёдер —
    человек лежит головой к камере, и это тоже даст большой угол (почти 180°).
    """
    sides = []
    for sh, hip in ((L_SHOULDER, L_HIP), (R_SHOULDER, R_HIP)):
        if kpts[sh][2] >= kp_conf and kpts[hip][2] >= kp_conf:
            sides.append((kpts[sh], kpts[hip]))
    if not sides:
        return None, 0.0
    sx = sum(s[0][0] for s in sides) / len(sides)
    sy = sum(s[0][1] for s in sides) / len(sides)
    hx = sum(s[1][0] for s in sides) / len(sides)
    hy = sum(s[1][1] for s in sides) / len(sides)
    dx, dy = sx - hx, sy - hy            # ось y в картинке направлена ВНИЗ
    length = math.hypot(dx, dy)
    if length < 1:
        return None, 0.0
    return math.degrees(math.atan2(abs(dx), -dy)), length


@dataclass
class Track:
    tid: int
    baseline_len: int
    state: str = UNKNOWN
    zone: str | None = None              # сглаженная зона
    raw_zone: str | None = None          # зона в этом кадре (до сглаживания)
    cue: str = ""                        # каким признаком решили (для подписи на видео)
    box: tuple = (0, 0, 0, 0)
    kpts: object = None
    last_seen: float = 0.0
    still: deque = field(default_factory=deque)      # (t, зона, скорость) за still_check_s — для сигнала CHECK
    checked: bool = False                            # сигнал CHECK уже дан (сбрасывается, когда встал)
    id_since: float | None = None        # с какого момента у него ЭТОТ номер (новый или переданный при смене номера)
    last_up_t: float | None = None       # когда последний раз стоял
    down_since: float | None = None      # когда перешёл в горизонталь
    up_since: float | None = None        # когда снова встал (для снятия тревоги)
    event: dict | None = None            # текущее событие падения (строка CSV)
    earlier_ids: list = field(default_factory=list)
    votes: deque = field(default_factory=deque)
    aspects: deque = None                # эталон: ширина/высота, пока стоял (под углом)
    longs: deque = None                  # эталон: длинная сторона рамки, пока стоял (сверху)
    path: deque = field(default_factory=deque)   # (t, x, y, длина) за still_window_s, в координатах текущего кадра
    speed: float | None = None           # скорость в длинах тела / с (с поправкой на движение дрона)
    wait_votes: dict = field(default_factory=dict)   # зоны за время ожидания тревоги (FALL?)
    wait_speeds: list = field(default_factory=list)  # скорости за время ожидания тревоги
    wait_down_t: deque = field(default_factory=deque)  # когда видели лежащим за последние lying_alarm_s (FALL?)
    reach: deque = field(default_factory=deque)      # (t, dx, dy): плечи относительно щиколоток, по точкам тела

    def __post_init__(self):
        self.aspects = deque(maxlen=self.baseline_len)
        self.longs = deque(maxlen=self.baseline_len)


class FallMonitor:
    def __init__(self, cfg, analysis_fps, frame_size=None):
        self.cfg = cfg
        self.analysis_fps = analysis_fps # сколько кадров в секунду анализируем (для «видели ли его все N секунд»)
        self.frame_size = frame_size     # (ширина, высота) кадра — для правила «рамка у края»
        self.tracks: dict[int, Track] = {}
        self.events: list[dict] = []
        self.checks: list[dict] = []     # сигналы «лежит без движения» для оператора (не тревоги)
        self.cancelled = 0               # сколько FALL? отменено проверкой перед тревогой
        # сколько замеров «стоя» хранить для эталона формы рамки
        self.baseline_len = max(3, round(cfg.baseline_window_s * analysis_fps))
        self.baseline_min = max(3, self.baseline_len // 4)

        # скорость падения по точкам тела (в старых конфигах этих строк может не быть — тогда правило выключено)
        self.fall_speed_min = getattr(cfg, "fall_speed_min", 0)
        self.fall_win_s = getattr(cfg, "fall_speed_window_s", 0.3)
        self.fall_back_s = getattr(cfg, "fall_speed_back_s", 1.5)

        if getattr(cfg, "pose_mode", "geometry") != "geometry":
            raise ValueError("pose_mode: режимы с нейросетью позы удалены, остался только geometry")
        if cfg.camera_view not in ("auto", OBLIQUE, NADIR):
            raise ValueError(f"camera_view: ожидается auto, oblique или nadir, а не {cfg.camera_view!r}")
        self.view = None if cfg.camera_view == "auto" else cfg.camera_view
        self.view_reason = "" if self.view is None else "задан вручную"
        self.view_sure = self.view is not None            # False — ракурс взят по умолчанию, людей было мало
        self._view_samples: dict[int, list[float]] = {}   # tid -> замеры ширина/высота
        self._view_first_t: float | None = None

    # ------------------------------------------------------------------
    def update(self, t, people, warp=None):
        """people: список (tid, box, kpts|None). warp: сдвиг камеры 2x3 с прошлого
        анализируемого кадра (или None). Возвращает список Track, видимых в кадре."""
        if self.view is None:
            self._decide_view(t, people)
        if warp is not None:     # дрон сдвинулся (снизился, приблизил) -> пересчитать прошлые положения и размеры
            (a, b, tx), (c, d, ty) = warp
            k = min(1.25, max(0.8, math.hypot(a, c)))   # масштаб; больше 25% за кадр — ошибка оценки сдвига
            for tr in self.tracks.values():
                tr.path = deque((pt, a * x + b * y + tx, c * x + d * y + ty, L * k) for pt, x, y, L in tr.path)
                tr.longs = deque((L * k for L in tr.longs), maxlen=tr.longs.maxlen)
                tr.reach = deque((pt, a * dx + b * dy, c * dx + d * dy) for pt, dx, dy in tr.reach)
        current = {p[0] for p in people}
        visible = []
        for tid, box, kpts, *_ in people:
            tr = self.tracks.get(tid)
            if tr is None:
                tr = self._inherit(tid, box, kpts, t, current) or Track(tid, self.baseline_len)
                tr.id_since = t
                self.tracks[tid] = tr
            tr.box, tr.kpts, tr.last_seen = box, kpts, t
            self._update_speed(tr, t, box)
            self._update_reach(tr, t, box, kpts)

            tr.raw_zone = self.classify(tr, box, kpts)
            tr.zone = self._vote(tr.votes, tr.raw_zone, t)
            self._step(tr, t)
            self._still_check(tr, t)
            self._partly_check(tr, t)

            # эталон формы пополняем, только когда человек уверенно стоит, поза в этом кадре видна
            # и рамка сама по себе похожа на стоящего — иначе эталон «уползает» (медленная смена
            # формы, рамка, обрезанная краем кадра)
            if tr.raw_zone is not None and tr.zone == UP and tr.state == UPRIGHT and self._upright_shape(box):
                tr.aspects.append(self._aspect(box))
                tr.longs.append(max(box[2] - box[0], box[3] - box[1]))
            visible.append(tr)

        # FALL? и пропал (детектор потерял лежащего, номер никому не перешёл) — просим оператора посмотреть
        # (только если лежащим его видели lost_seen_min_s: иначе это мелькающие рамки)
        lost_min = getattr(self.cfg, "lost_seen_min_s", 0)
        for tr in self.tracks.values():
            if tr.tid not in current and tr.state == FALLING and not tr.checked and tr.zone == DOWN and lost_min \
                    and tr.last_seen - tr.down_since >= lost_min and t - tr.last_seen > self.cfg.inherit_s:
                self._add_check(tr, t, "lost")

        # забываем тех, кого давно нет
        for tid in [k for k, v in self.tracks.items() if t - v.last_seen > self.cfg.forget_s]:
            del self.tracks[tid]
        return visible

    # ------------------------------------------------------------------
    @staticmethod
    def _aspect(box):
        x1, y1, x2, y2 = box
        return max(1.0, x2 - x1) / max(1.0, y2 - y1)

    def _update_speed(self, tr, t, box):
        """Скорость = смещение центра рамки за still_window_s (в координатах текущего
        кадра, то есть с поправкой на движение дрона), делённое на длину тела."""
        w = self.cfg.still_window_s
        tr.path.append((t, (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, max(box[2] - box[0], box[3] - box[1])))
        while tr.path and t - tr.path[0][0] > w:
            tr.path.popleft()
        t0, x0, y0, _ = tr.path[0]
        if t - t0 >= 0.8 * w:
            length = median(p[3] for p in tr.path)
            tr.speed = math.hypot(tr.path[-1][1] - x0, tr.path[-1][2] - y0) / max(1.0, length) / (t - t0)
        else:
            tr.speed = None

    def _update_reach(self, tr, t, box, kpts):
        """Запоминаем вектор «щиколотки -> плечи» (если точки видны). Он не зависит от того,
        идёт ли человек и летит ли дрон, и резко меняется, когда человек падает в любую сторону."""
        c = self.cfg
        if kpts is not None and max(box[2] - box[0], box[3] - box[1]) >= c.min_keypoint_px:
            sh = [kpts[i] for i in (L_SHOULDER, R_SHOULDER) if kpts[i][2] >= c.keypoint_conf]
            an = [kpts[i] for i in (L_ANKLE, R_ANKLE) if kpts[i][2] >= c.keypoint_conf]
            if sh and an:
                tr.reach.append((t, sum(p[0] for p in sh) / len(sh) - sum(p[0] for p in an) / len(an),
                                 sum(p[1] for p in sh) / len(sh) - sum(p[1] for p in an) / len(an)))
        while tr.reach and t - tr.reach[0][0] > self.fall_back_s + self.fall_win_s:
            tr.reach.popleft()

    def _fall_speed(self, tr):
        """Наибольшая скорость плеч относительно щиколоток за последние fall_speed_back_s,
        в ростах за секунду (рост — рамка этого же человека стоя). None — точек или роста нет."""
        if len(tr.longs) < 3:
            return None
        height, best, pts = median(tr.longs), None, list(tr.reach)
        for i, (t0, x0, y0) in enumerate(pts):
            for t1, x1, y1 in pts[i + 1:]:
                if t1 - t0 >= self.fall_win_s - 0.02:         # первая точка через fall_speed_window_s
                    if t1 - t0 <= self.fall_win_s * 1.6:      # (если точки не пропадали надолго)
                        v = math.hypot(x1 - x0, y1 - y0) / (t1 - t0) / height
                        best = v if best is None else max(best, v)
                    break
        return best

    def _went_down_fast(self, tr, up, down):
        """Упал (быстро) или лёг сам (медленно)? up — когда последний раз стоял, down — когда лёг."""
        tr_fast = down - up <= self.cfg.fall_transition_s
        v = self._fall_speed(tr) if self.fall_speed_min and self.view == OBLIQUE else None
        # точки тела пропали ещё до того, как он лёг (мелкий человек, смазан при падении): скорость тогда
        # посчитана только по ходьбе и занижена — решаем по времени перехода, как для людей без точек
        stale = getattr(self.cfg, "fall_speed_stale_s", 0)
        if v is not None and stale and (not tr.reach or down - tr.reach[-1][0] > stale):
            v = None
        return (tr_fast if v is None else v >= self.fall_speed_min), v

    def _at_edge(self, box):
        if self.frame_size is None:
            return False
        m, (fw, fh) = self.cfg.edge_margin_px, self.frame_size
        return box[0] <= m or box[1] <= m or box[2] >= fw - m or box[3] >= fh - m

    def _upright_shape(self, box):
        """Похожа ли рамка на стоящего человека сама по себе (без сравнения с эталоном).
        Под углом: узкая и высокая; сверху: компактное «пятно»."""
        w, h = max(1.0, box[2] - box[0]), max(1.0, box[3] - box[1])
        if self.view == NADIR:
            return max(w, h) / min(w, h) < self.cfg.nadir_elong_upright_max
        return w / h <= self.cfg.aspect_abs_upright_max

    def _decide_view(self, t, people):
        """auto: ракурс по форме рамок людей. Каждый человек (track_id) голосует
        один раз — медианой своего ширина/высота. Решаем через view_auto_s секунд
        после появления первого человека, если набралось view_min_tracks человек;
        ждём до view_max_wait_s и берём camera_view_default: по одному-двум людям форме
        верить нельзя (лежащий под углом похож на стоящего, снятого сверху)."""
        c = self.cfg
        for tid, box, *_ in people:
            if self._view_first_t is None:
                self._view_first_t = t
            self._view_samples.setdefault(tid, []).append(self._aspect(box))
        if self._view_first_t is None:
            return
        waited = t - self._view_first_t
        votes = [median(v) for v in self._view_samples.values() if len(v) >= 3]
        if waited < c.view_auto_s or (len(votes) < c.view_min_tracks and waited < c.view_max_wait_s):
            return
        if len(votes) >= c.view_min_tracks:
            m = median(votes)
            self.view_sure = True
            self.view = NADIR if m >= c.view_nadir_min_wh else OBLIQUE
            self.view_reason = f"auto: медиана ширина/высота {m:.2f}, голосов {len(votes)}"
        else:
            self.view = c.camera_view_default
            self.view_reason = f"auto: людей всего {len(votes)}, взят camera_view_default"

    def classify(self, tr, box, kpts):
        """Зона позы UP / MID / DOWN в одном кадре (или None — не понять)."""
        if self.view is None:
            tr.cue = "view?"                    # ракурс ещё не определён
            return None
        if self._at_edge(box):
            tr.cue = "edge"                     # рамка обрезана краем кадра — форма искажена
            return None
        return self._classify_nadir(tr, box) if self.view == NADIR else self._classify_oblique(tr, box, kpts)

    def _classify_nadir(self, tr, box):
        """Съёмка сверху: стоящий — компактное «пятно», лежащий — вытянутая полоса
        в любом направлении, длиннее, чем был он же стоя."""
        c = self.cfg
        w, h = max(1.0, box[2] - box[0]), max(1.0, box[3] - box[1])
        elong, long_side = max(w, h) / min(w, h), max(w, h)

        if len(tr.longs) >= self.baseline_min:
            grow = long_side / median(tr.longs)
            tr.cue = f"e{elong:.1f} L{grow:.1f}"
            if elong >= c.nadir_elong_lying_min and grow >= c.nadir_size_factor:
                return DOWN
            if elong < c.nadir_elong_upright_max and grow < c.nadir_size_factor:
                return UP
            return MID

        tr.cue = f"e{elong:.1f}"                # эталона нет — только вытянутость
        if elong < c.nadir_elong_upright_max:
            return UP
        if elong >= c.nadir_elong_lying_min:
            return DOWN
        return MID

    def _classify_oblique(self, tr, box, kpts):
        """Съёмка под углом: стоящий — узкая высокая рамка, лежащий — широкая."""
        c = self.cfg
        x1, y1, x2, y2 = box
        size = max(x2 - x1, y2 - y1)

        # Признак 1: угол туловища по точкам тела
        if kpts is not None and size >= c.min_keypoint_px:
            ang, length = torso_angle(kpts, c.keypoint_conf)
            if ang is not None and length >= c.torso_min_frac * size:
                tr.cue = f"{ang:.0f}deg"
                if ang <= c.torso_upright_max_deg:
                    return UP
                if ang >= c.torso_lying_min_deg:
                    return DOWN
                return MID

        aspect = self._aspect(box)
        # Признак 2: сравниваем человека с ним же самим, пока он стоял
        if len(tr.aspects) >= self.baseline_min:
            ratio = aspect / median(tr.aspects)
            tr.cue = f"x{ratio:.1f}"
            if ratio < c.aspect_up_factor:
                return UP
            # «Лежит» — только если рамка и выросла, и сама по себе шире, чем у стоящего:
            # иначе присевший человек, который стоя был очень узким, выглядит как упавший.
            if ratio >= c.aspect_down_factor and aspect > c.aspect_abs_upright_max:
                return DOWN
            return MID

        # Признак 3: эталона ещё нет — абсолютная форма рамки
        tr.cue = f"w/h {aspect:.1f}"
        if aspect <= c.aspect_abs_upright_max:
            return UP
        if aspect >= c.aspect_abs_lying_min:
            return DOWN
        return MID

    def _vote(self, votes, zone, t):
        """Сглаживание: зона с наибольшим числом голосов за последние vote_window_s секунд
        (при равенстве — самая свежая). None, если ни в одном кадре окна позу понять не удалось:
        тогда автомат ничего не решает, а не держит прошлую зону."""
        votes.append((t, zone))
        while t - votes[0][0] > self.cfg.vote_window_s:
            votes.popleft()
        counts = Counter(z for _, z in votes if z is not None)
        best = max(counts.values(), default=0)
        return next((z for _, z in reversed(votes) if z is not None and counts[z] == best), None)

    def _step(self, tr, t):
        """Конечный автомат: меняет tr.state по сглаженной зоне."""
        c = self.cfg
        z = tr.zone

        # «Лежит» (LYING), но поза переходная и человек перемещается — значит, он встал и идёт: при ходьбе
        # рамка то шире, то уже, и «стоит» recover_s подряд может не набраться. Тревогу (FALL) это не снимает.
        walking = tr.state == LYING and z == MID and tr.speed is not None and tr.speed > c.still_speed_max

        if z == UP or walking:
            if z == UP:
                tr.last_up_t = t
            if tr.state in (FALLING, FALLEN, LYING):
                if tr.up_since is None:
                    tr.up_since = t
                if t - tr.up_since >= c.recover_s:      # встал и стоит -> снимаем тревогу
                    if tr.event is not None:
                        tr.event["recovered_s"] = round(t, 2)
                        tr.event = None
                    tr.state, tr.down_since, tr.up_since = UPRIGHT, None, None
            else:
                tr.state = UPRIGHT

        elif z == DOWN:
            tr.up_since = None
            if tr.state in (UNKNOWN, UPRIGHT):
                tr.down_since = down = t
                up = tr.last_up_t                       # когда последний раз стоял
                if up is None:
                    tr.state = LYING                    # стоящим его не видели
                else:
                    fast, v = self._went_down_fast(tr, up, down)
                    if fast:
                        tr.state = FALLING              # быстрый переход = падение
                        tr.event = {"track_id": tr.tid,
                                    "fall_start_s": round(up, 2),
                                    "transition_s": round(down - up, 2),
                                    "fall_speed": "" if v is None else round(v, 2)}
                        tr.wait_votes, tr.wait_speeds = {}, []
                        tr.wait_down_t = deque()
                    else:
                        tr.state = LYING                # ложился медленно

        elif z == MID:
            tr.up_since = None                          # переходная поза: ничего не решаем

        # FALL? — копим, как человек вёл себя во время ожидания, и через lying_alarm_s решаем
        if tr.state == FALLING:
            if z is not None:
                tr.wait_votes[z] = tr.wait_votes.get(z, 0) + 1
            if z == DOWN:
                tr.wait_down_t.append(t)
            while tr.wait_down_t and t - tr.wait_down_t[0] > c.lying_alarm_s:
                tr.wait_down_t.popleft()
            if tr.speed is not None:
                tr.wait_speeds.append(tr.speed)
            if t - tr.down_since >= c.lying_alarm_s:
                self._check_alarm(tr, t, z)

    def _still_check(self, tr, t):
        """Сигнал CHECK: человек лежит и не двигается still_check_s, а тревоги нет (лёг медленно,
        сполз, упал так, что «быстро» не распознали). Это не тревога о падении, а просьба к оператору
        посмотреть. Видели лежащим >= alarm_down_share всего времени still_check_s и медиана скорости
        <= still_speed_max (возраст номера не требуется: 10 с наблюдения и так длинные, а при частой
        смене номера сигнал не должен пропасть)."""
        c = self.cfg
        n_fall = getattr(c, "still_check_s", 0) or 0
        n_lie = getattr(c, "lying_check_s", 0) or n_fall   # LYING (лёг сам, медленно или быстро) — своё время
        n_win = max(n_fall, n_lie)
        if not n_win:
            return
        tr.still.append((t, tr.zone, tr.speed))
        while t - tr.still[0][0] > n_win:
            tr.still.popleft()
        if tr.state in (UNKNOWN, UPRIGHT):
            tr.checked = False                          # встал — следующий раз снова можно сигналить
            return
        n = n_lie if tr.state == LYING else n_fall
        if not n or tr.checked or tr.state not in (LYING, FALLING) or tr.zone != DOWN:
            return
        recent = [x for x in tr.still if t - x[0] <= n]
        if t - recent[0][0] < 0.95 * n:
            return
        down = sum(z == DOWN for _, z, _ in recent)
        speeds = [v for _, _, v in recent if v is not None]
        if down >= c.alarm_down_share * n * self.analysis_fps and len(speeds) >= 3 \
                and median(speeds) <= c.still_speed_max:
            self._add_check(tr, t, "still")

    def _partly_check(self, tr, t):
        """FALL? длится still_check_s, а решения нет: человека видно урывками (меньше alarm_down_share кадров),
        поэтому ни FALL, ни CHECK «лежит без движения» не наберутся. Просим оператора посмотреть."""
        n = getattr(self.cfg, "still_check_s", 0)
        if n and tr.state == FALLING and not tr.checked and t - tr.down_since >= n:
            self._add_check(tr, t, "partly")

    def _add_check(self, tr, t, reason):
        tr.checked = True
        self.checks.append({"track_id": tr.tid, "check_s": round(t, 2), "box": tr.box, "state": tr.state,
                            "earlier_ids": " ".join(map(str, tr.earlier_ids)), "reason": reason})

    def _check_alarm(self, tr, t, z):
        """Тревога, только если человек действительно лежал всё это время и не перемещался.
        Иначе FALL? отменяется: человек встал и пошёл, или это предмет, который несут."""
        c = self.cfg
        if z is None:
            return                                      # позу сейчас не понять (у края кадра) — ждём
        n = sum(tr.wait_votes.values())
        share = tr.wait_votes.get(DOWN, 0) / n if n else 0.0
        speed = median(tr.wait_speeds) if len(tr.wait_speeds) >= 3 else None
        moving = speed is not None and speed > c.still_speed_max
        # Видели ли мы его лежащим достаточно долго? Кадры, где человека не было видно (ушёл за край
        # кадра, сменил номер), «лежит» не считаются: тревога — только про того, кого правда видели.
        # (Okutama 2.2.9: дрон быстро летел, человек 24 кадра из ~60 был виден -> была ложная тревога.)
        # Считаем за ПОСЛЕДНИЕ lying_alarm_s, а не с начала падения: иначе того, кого видно урывками,
        # кадры «лежит» рано или поздно набирались, и тревога только откладывалась.
        seen_enough = len(tr.wait_down_t) >= c.alarm_down_share * c.lying_alarm_s * self.analysis_fps
        # ...и с нынешним номером его видно хотя бы recover_s: историю при смене номера передаём по догадке
        # («рядом и похож по размеру»), и тревога в первом же кадре нового номера — тревога про незнакомца.
        # Но если трекер меняет номер лежащему чаще, чем раз в recover_s, тревога не должна пропасть:
        # после 2 * lying_alarm_s ожидания возраст номера уже не важен (тревога позже, но не теряется).
        seen_enough = seen_enough and (t - tr.id_since >= c.recover_s or t - tr.down_since >= 2 * c.lying_alarm_s)
        if share < c.alarm_down_share or moving:
            self.cancelled += 1
            tr.event = None
            tr.state = LYING if z == DOWN else UPRIGHT
            if tr.state == UPRIGHT:
                tr.down_since = None
        elif z == DOWN and seen_enough and self.view == NADIR and getattr(c, "nadir_fall_as_check", False):
            # сверху стоящего от лежащего по рамке не отличить (быстро легла на коврик = «упала»):
            # вместо тревоги — CHECK, оператор посмотрит сам (выключено по умолчанию)
            tr.event = None
            tr.state = LYING
            self._add_check(tr, t, "nadir")
        elif z == DOWN and seen_enough:
            tr.state = FALLEN                           # лежит и не двигается -> тревога
            tr.event.update(alarm_s=round(t, 2), box=tr.box,
                            earlier_ids=" ".join(map(str, tr.earlier_ids)), recovered_s="",
                            down_share=round(share, 2), speed="" if speed is None else round(speed, 2))
            self.events.append(tr.event)
        # иначе (лежал, не двигался, но именно сейчас не DOWN или видели мало) — ждём, остаётся FALL?

    def _looks_upright(self, box, kpts):
        """Похож ли человек в рамке на стоящего: по углу туловища, если точкам тела можно
        доверять (под углом), иначе по форме самой рамки."""
        c = self.cfg
        size = max(box[2] - box[0], box[3] - box[1])
        if self.view != NADIR and kpts is not None and size >= c.min_keypoint_px:
            ang, length = torso_angle(kpts, c.keypoint_conf)
            if ang is not None and length >= c.torso_min_frac * size:
                return ang <= c.torso_upright_max_deg
        return self._upright_shape(box)

    def _inherit(self, tid, box, kpts, t, current):
        """Новый ID появился рядом с человеком, которого только что потеряли?
        При падении рамка резко меняет форму, и трекер может выдать новый номер.
        Тогда переносим историю, чтобы не потерять уже начавшееся падение."""
        c = self.cfg
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        upright = None                                  # похож ли новый человек на стоящего (если понадобится)
        best, best_d = None, None
        for old in self.tracks.values():
            if old.tid in current or t - old.last_seen > c.inherit_s:
                continue
            # где он был в последний раз — в координатах ТЕКУЩЕГО кадра (путь сдвигается вместе с дроном)
            _, ox, oy, old_long = old.path[-1]
            # новая рамка должна быть похожа по размеру: человек при падении не уменьшается вдвое
            size_ratio = max(box[2] - box[0], box[3] - box[1]) / max(1.0, old_long)
            if not c.inherit_size_min <= size_ratio <= c.inherit_size_max:
                continue
            # лежащего (или падающего) не отдаём тому, кто рядом стоит: это другой человек, например помощник
            if old.state in (FALLING, LYING):
                if upright is None:
                    upright = self._looks_upright(box, kpts)
                if upright:
                    continue
            d = math.hypot(cx - ox, cy - oy)
            if d <= c.inherit_dist * old_long and (best_d is None or d < best_d):
                best, best_d = old, d
        if best is None:
            return None
        del self.tracks[best.tid]
        best.earlier_ids.append(best.tid)
        best.tid = tid
        if best.event is not None:
            best.event["track_id"] = tid
            if "earlier_ids" in best.event:
                best.event["earlier_ids"] = " ".join(map(str, best.earlier_ids))
        return best
