"""Screen capture via mss: full screen, ROI, saving frames to disk."""
# ^ докстринг модуля: захват экрана через библиотеку mss — весь экран,
#   произвольный прямоугольник (ROI) и сохранение кадров на диск

from __future__ import annotations
# ^ PEP 563: аннотации типов хранятся как строки и не вычисляются при импорте,
#   поэтому запись `str | Path` работает даже на старых версиях Python

import time  # time — таймер (perf_counter) и паузы (sleep) для записи кадров с интервалом
from pathlib import Path  # Path — объектная работа с путями (mkdir, склейка частей пути)

import cv2  # OpenCV — конвертация цветовых пространств (BGRA→BGR) и запись PNG
import mss  # mss — быстрый захват пикселей экрана (скриншоты регионов)
import numpy as np  # NumPy — кадры представлены как массивы ndarray


def _make_dpi_aware() -> None:
    # ^ служебная функция (подчёркивание = «внутренняя, не для импорта снаружи»):
    #   включает процессу режим учёта DPI и ничего не возвращает
    # On Windows with 125%/150% scaling, coordinates would otherwise mismatch
    # the physical pixels that mss returns.
    # ^ смысл исходного комментария: при масштабировании Windows 125%/150%
    #   логические координаты не совпадали бы с физическими пикселями от mss

    import sys  # локальный импорт sys — нужен только внутри этой функции

    if sys.platform == "win32":
        # ^ выполняем настройку только под Windows (на Linux/macOS — пропускаем)

        import ctypes  # ctypes — вызов функций WinAPI прямо из Python

        try:
            # ^ современный способ (Windows 8.1+) может отсутствовать — ловим ошибку
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
            # ^ 2 = PROCESS_PER_MONITOR_DPI_AWARE: процесс требует работать с
            #   физическими (немасштабированными) пикселями каждого монитора
        except Exception:
            # ^ shcore недоступен (старая система) — пробуем совместимый способ
            try:
                ctypes.windll.user32.SetProcessDPIAware()
                # ^ упрощённый вариант (Windows 7): «system DPI aware»
            except Exception:
                # ^ не сработало и это — молча продолжаем без DPI-aware
                pass
                # ^ снимок всё равно будет сделан, просто в масштабированных координатах


class ScreenCapture:
    """Captures one monitor. Use as context manager or call close()."""
    # ^ класс-обёртка над mss для захвата одного монитора; использовать как
    #   контекстный менеджер (`with ScreenCapture() as cap:`) либо явно close()

    def __init__(self, monitor: int = 0) -> None:
        # ^ конструктор: monitor — номер монитора в списке mss
        #   (0 = весь виртуальный рабочий стол, 1+ = конкретные физические)
        _make_dpi_aware()
        # ^ включаем DPI-aware, чтобы координаты ROI совпадали с физическими пикселями
        self._sct = mss.mss()
        # ^ создаём объект mss — он даёт доступ к снимкам экрана
        if not 0 <= monitor < len(self._sct.monitors):
            # ^ проверяем номер монитора: он должен быть в допустимом диапазоне
            self._sct.close()
            # ^ номер некорректен — сначала освобождаем ресурсы mss…
            raise ValueError(f"monitor {monitor} not found")
            # ^ …и сообщаем вызывающему коду об ошибке
        self._monitor = dict(self._sct.monitors[monitor])
        # ^ запоминаем геометрию выбранного монитора (left/top/width/height)
        #   копией dict, чтобы не зависеть от внутреннего состояния mss

    def __enter__(self) -> ScreenCapture:
        # ^ вызывается при входе в блок `with ScreenCapture() as cap:`
        return self  # возвращаем сам объект для работы внутри блока

    def __exit__(self, *exc) -> None:
        # ^ вызывается при выходе из with (обычном или с исключением);
        #   *exc — информация об исключении, здесь она не нужна
        self.close()  # гарантированно освобождаем ресурсы mss

    def close(self) -> None:
        # ^ явное закрытие (тот же эффект, что __exit__), если используется без with
        self._sct.close()  # завершаем сессию захвата mss

    @property
    def screen_size(self) -> tuple[int, int]:
        # ^ свойство (доступ без скобок: cap.screen_size) — размер монитора
        return self._monitor["width"], self._monitor["height"]
        # ^ возвращаем кортеж (ширина, высота) в пикселях

    def grab_full(self) -> np.ndarray:
        """Whole screen as a BGR image."""
        # ^ снимок всего монитора; результат — BGR-изображение (формат OpenCV)
        return self._grab(self._monitor)
        # ^ передаём геометрию всего монитора низкоуровневому методу _grab

    def grab_roi(self, x: int, y: int, w: int, h: int) -> np.ndarray:
        """Only the given rectangle (clipped to screen borders)."""
        # ^ снимок только заданного прямоугольника: x, y — левый верхний угол,
        #   w, h — ширина и высота; прямоугольник обрезается по границам экрана
        sw, sh = self.screen_size
        # ^ размеры экрана: sw — ширина, sh — высота
        x, y = max(x, 0), max(y, 0)
        # ^ отрицательные координаты прижимаем к левому/верхнему краю (к нулю)
        w, h = min(w, sw - x), min(h, sh - y)
        # ^ ширину/высоту урезаем, чтобы не вылезти за правый/нижний край
        #   (sw - x — сколько пикселей осталось от x до правого края экрана)
        if w <= 0 or h <= 0:
            # ^ после обрезки не осталось ни одного пикселя — ROI целиком вне экрана
            raise ValueError(f"ROI ({x}, {y}, {w}, {h}) is outside the screen {sw}x{sh}")
            # ^ ошибка с фактическими координатами и размером экрана
        return self._grab({
            "left": self._monitor["left"] + x,
            # ^ абсолютная X-координата региона = смещение монитора + локальная x
            "top": self._monitor["top"] + y,
            # ^ абсолютная Y-координата = смещение монитора сверху + локальная y
            "width": w,  # ширина захвата (уже обрезанная по границам)
            "height": h,  # высота захвата (уже обрезанная по границам)
        })
        # ^ mss принимает регион словарём с ключами left/top/width/height

    def _grab(self, region: dict) -> np.ndarray:
        # ^ низкоуровневый захват произвольного региона: region — dict с
        #   ключами left/top/width/height в абсолютных координатах экрана
        shot = self._sct.grab(region)
        # ^ снимаем регион: shot — объект mss с сырыми пикселями формата BGRA
        arr = np.asarray(shot, dtype=np.uint8).reshape(shot.height, shot.width, 4)
        # ^ превращаем сырые байты в массив формы (высота, ширина, 4 канала),
        #   где 4 канала — Blue, Green, Red, Alpha; тип — uint8 (0..255)
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        # ^ отбрасываем альфа-канал: BGRA → привычный 3-канальный BGR


def save_image(path: str | Path, frame: np.ndarray) -> None:
    # ^ сохраняет кадр (массив BGR) в файл изображения по пути path
    path = Path(path)
    # ^ приводим путь к Path, если передали обычную строку
    path.parent.mkdir(parents=True, exist_ok=True)
    # ^ создаём родительский каталог (и все вложенные), если его ещё нет
    if not cv2.imwrite(str(path), frame):
        # ^ cv2.imwrite выбирает формат по расширению (.png) и возвращает bool;
        #   str(path) — потому что cv2 не всегда корректно принимает Path
        raise IOError(f"failed to write {path}")
        # ^ imwrite вернул False (нет прав, плохой путь) — сообщаем об ошибке


def record_frames(
    cap: ScreenCapture,  # объект захвата экрана
    roi: tuple[int, int, int, int],  # прямоугольник миникарты (x, y, w, h)
    count: int,  # сколько кадров записать
    output_dir: str | Path,  # каталог для сохранения PNG-файлов
    interval_ms: int = 100,  # интервал между кадрами, мс (по умолчанию 100)
) -> list[Path]:
    # ^ функция записи серии кадров; возвращает список путей к сохранённым файлам
    """Save `count` ROI frames as frame_000001.png, ... with a fixed interval."""
    # ^ смысл: сохранить count кадров ROI как frame_000001.png и далее
    #   с фиксированным интервалом между кадрами
    output_dir = Path(output_dir)
    # ^ нормализуем выходной каталог до Path
    output_dir.mkdir(parents=True, exist_ok=True)
    # ^ создаём каталог (и все вложенные), если он не существует
    x, y, w, h = roi
    # ^ распаковываем кортеж ROI на отдельные координаты
    paths = []  # сюда соберём пути ко всем сохранённым кадрам
    started = time.perf_counter()
    # ^ момент старта записи по монотонному таймеру (не скачет при смене системного времени)
    for i in range(1, count + 1):
        # ^ цикл по номерам кадров от 1 до count включительно
        frame = cap.grab_roi(x, y, w, h)
        # ^ снимаем очередной кадр области миникарты
        path = output_dir / f"frame_{i:06d}.png"
        # ^ путь вида frames/frame_000001.png: 6 цифр с ведущими нулями,
        #   чтобы файлы сортировались по имени в порядке записи
        save_image(path, frame)
        # ^ пишем кадр на диск (каталог уже создан выше)
        paths.append(path)
        # ^ запоминаем путь для возврата из функции
        print(f"\rframe {i}/{count}", end="")
        # ^ прогресс в одну строку: \r возвращает курсор в начало строки,
        #   end="" не переводит строку — каждый следующий кадр затирает прошлый счётчик
        remaining = started + interval_ms / 1000 * i - time.perf_counter()
        # ^ сколько секунд осталось до планового момента i-го кадра
        #   (старт + i * интервал): так компенсируется время захвата и записи,
        #   и кадры идут ровно через interval_ms, а не «интервал + время работы»
        if remaining > 0:
            # ^ если закончили раньше расписания — ждём ровно до планового момента
            time.sleep(remaining)
            # ^ пауза на оставшееся время (если remaining <= 0 — уже отстаём, не спим)
    print(f"\nsaved {count} frames to {output_dir}")
    # ^ итоговое сообщение: \n завершает строку с бегущим счётчиком кадров
    return paths
    # ^ возвращаем список путей ко всем записанным файлам
