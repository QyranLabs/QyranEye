# INFOMATRIX-ASIA 2027 · AI Solutions: тексты для заявки

Онлайн-отбор: три ссылки в форме, краткое описание, демо-видео на YouTube (до 2 минут) и документация в PDF.
Тексты для формы — на английском, их можно копировать как есть.

## 1. Поля формы

| Поле | Что вставить |
|---|---|
| GitHub Repository Link (Optional) | `https://github.com/QyranLabs/QyranEye` |
| YouTube Demo Link | ссылка на ролик после загрузки (раздел 3) |
| Documentation/Presentation Link | `https://github.com/QyranLabs/QyranEye/blob/main/docs/infomatrix/QyranEye_Infomatrix.pdf` |

Обе ссылки на GitHub открываются без входа в аккаунт (проверено 8 декабря 2026).

## 2. Краткое описание (abstract)

```text
QyranEye is an AI application that finds people who fell in drone video, so rescue teams know where to look first. After a search flight, operators still watch the footage by eye, and a person lying in grass or snow is often just 60 pixels in size. QyranEye finds every person with a YOLO26 detector, follows each one with BoT-SORT while the drone moves, and reads the body posture from keypoints. Our fall logic raises a FALL alarm only when a person falls fast and is still lying 4 seconds later; someone lying still for 10 seconds without a fall gets a CHECK signal. The operator gets an annotated video, a timeline and CSV reports, and makes the final decision. In our tests on public drone datasets, it found 86% of people and gave no false fall alarms on 76 clips. It runs offline on a laptop.
```

Одной строкой, если форма просит короткое описание:

```text
QyranEye: AI that finds people who fell in drone video, so rescuers check the right spot first.
```

## 3. Видео на YouTube

- Файл: `docs/infomatrix/QyranEye_demo.mp4` (1:50, 1920×1080, 30 кадров/с). В git его нет (`*.mp4` в `.gitignore`), он лежит
  только локально. `QyranEye_demo_no_github.mp4` — тот же ролик без ссылки на GitHub в конце.
- Доступ: «Доступ по ссылке» или «Открытый доступ». Не «Ограниченный доступ»: жюри ролик не откроет.
- «Нет, это видео не для детей», категория «Наука и техника». Монетизацию не включать: кадры Okutama-Action под лицензией
  CC BY-NC-SA 3.0 (только некоммерческое использование).

Название:

```text
QyranEye: AI that finds people who fell in drone video (INFOMATRIX-ASIA 2027, AI Solutions)
```

Описание:

```text
QyranEye finds people who fell in drone video, so rescue teams check the right spot first. The video shows the working web app on a MacBook, offline: a real fall in the snow gives a FALL alarm; a drone video with 13 people gives no false alarm and one CHECK signal for a person lying still.

Team QyranLabs: Yertugan, Zhangir, Nadir · INFOMATRIX-ASIA 2027, AI Solutions
Source code: https://github.com/QyranLabs/QyranEye
Documentation: https://github.com/QyranLabs/QyranEye/blob/main/docs/infomatrix/QyranEye_Infomatrix.pdf
Online demo (videos up to 30 s): https://zhangir954--qyraneye-ui.us-east.modal.run

Test videos: Mixkit stock video 23814 (Mixkit free licence); Okutama-Action dataset (M. Barekatain et al., CVPR Workshops 2017; CC BY-NC-SA 3.0). Detection and keypoints: Ultralytics YOLO26. Captions and editing were prepared with the help of an AI assistant (see the AI Use Declaration in the documentation).
```

## 4. Озвучка (по желанию)

Ролик без звука, всё объясняют подписи на экране. Если хотите голос, прочитайте текст ниже под видео: время совпадает
с монтажом. Запишите в `voice.m4a` и соедините с роликом (видео не пережимается, звук дополняется тишиной до конца):

```bash
ffmpeg -i QyranEye_demo.mp4 -i voice.m4a -map 0:v -map 1:a -c:v copy -af apad -c:a aac -b:a 160k -shortest QyranEye_demo_voice.mp4
```

| Время | На экране | Текст |
|---|---|---|
| 0:00–0:04 | Название | QyranEye finds people who fell in drone video. |
| 0:04–0:13 | Проблема | After a search flight, rescuers watch hours of video by eye. A person who fell is tiny and easy to miss. |
| 0:13–0:17 | Решение | It raises an alarm when someone falls and stays down. |
| 0:17–0:23 | 1 · Upload a video | We upload a test video: a real fall in the snow. |
| 0:23–0:26 | 2 · Camera view | Choose the camera view, press Analyse. |
| 0:26–0:31 | 3 · Анализ, ×10 | The AI checks every frame, offline, on the laptop. |
| 0:31–0:35 | 4 · Result | One FALL alarm: the person fell and stayed down. |
| 0:35–0:44 | Annotated video | Green means standing, yellow a possible fall. Four seconds later the person is still down: the box turns red. |
| 0:44–0:53 | Events | Every event has a snapshot, the time and the fall speed. A click jumps to that moment. |
| 0:53–0:57 | Files | The team gets the video and CSV reports. |
| 0:57–1:04 | Видео с дрона, ×20 | Second test: a real drone video with thirteen people. |
| 1:04–1:13 | No false alarm | People sit and lie down on purpose. That is not a fall, so there is no alarm. |
| 1:13–1:25 | CHECK | One person has been lying still for ten seconds. That is not an alarm: QyranEye asks the operator to take a look. |
| 1:25–1:36 | Как работает ИИ | Neural networks find and track each person and read their posture. Our logic checks how fast they went down, then waits four seconds to confirm. |
| 1:36–1:45 | Результаты | On public drone datasets, QyranEye found 86 percent of people and gave no false fall alarms on 76 clips. |
| 1:45–1:50 | Конец | QyranEye points. A person decides. |

## 5. Проверить перед отправкой (по правилам конкурса)

- Участники: из Казахстана — школьники 7–12 классов, из других стран — от 12 до 18 лет на первый день финала.
  В команде 1–3 участника и один руководитель (Supervisor).
- П. 11.3: каждый участник должен уметь объяснить код и результаты, которые команда подаёт как свои.
- Приложение B в PDF (AI Use Declaration): проверьте, что всё описано так, как было на самом деле.
- П. 11.4: QyranEye показывали на Venture Startup Battle 2026. Это указано в PDF: коротко в конце раздела 3,
  а что нового с тех пор — в приложении C.
- Онлайн-демо на Modal должно работать до конца конкурса: не останавливайте приложение и следите за кредитами.
