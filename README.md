# minimap-tracker

Обнаружение и трекинг игроков (до 5 цветных кружков ~13 px с белой стрелкой
направления) на миникарте Dust2 по скриншотам. Кадр каждые 100 мс. Классический
CV: цветовые HSV-маски + circle fitting + multi-object tracking. Нейросети не нужны.

Полный план, обоснование выбора библиотек и best practices — в [PLAN.md](PLAN.md).

## Установка

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -e ".[dev]"
```

## Использование

Записать 100 кадров миникарты для калибровки (этап 1):

```bash
python -m minimap_tracker record --x 1600 --y 800 --w 400 --h 400 --count 100
```

Live-трекинг:

```bash
python -m minimap_tracker run --x 1600 --y 800 --w 400 --h 400 --debug
```

## Тесты

Синтетические кадры генерируются в тестах сами (изолированные игроки,
перекрытие ~70%, движение между кадрами) — реальная игра для отладки не нужна:

```bash
pytest
```

## Структура

```
minimap_tracker/
├── capture/screen.py    # mss: захват ROI миникарты
├── detect/masks.py      # HSV-маски игроков + маска белых стрелок
├── detect/candidates.py # edge → circle fit (Cx, Cy, R)
├── detect/arrow.py      # стрелка: угол + обратная проверка центра
├── track/tracker.py     # predict → match → update, стабильные ID
├── track/matching.py    # scoring кандидатов, венгерский алгоритм
├── models.py            # PlayerTrack, Detection, PlayerColor
└── config.py            # цвета игроков и параметры (калибровка)
```

## Калибровка на реальных кадрах

1. Записать кадры (`record`), открыть в любом просмотрщике, снять точные
   HSV-значения цветов игроков (пикер OpenCV: `python -c "import cv2; ..."`).
2. Прописать их в `minimap_tracker/config.py` (`PLAYERS`).
3. Подобрать `d_hue/d_sat/d_val` так, чтобы маски были чистыми.
4. Уточнить `radius_min/radius_max` по реальному диаметру кружков.

Внимание: красный цвет (H≈0) в HSV «оборачивается» на 179 — для него маску
делают двумя диапазонами (H 0–10 и 169–179); сейчас в конфиге стоит один,
уточнить при калибровке.
