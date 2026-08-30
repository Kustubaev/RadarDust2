import os
import time
import queue
import threading
from datetime import datetime

import mss
from PIL import Image

import config


def build_path(prefix, ts):
    if config.UNIQUE_NAMES:
        name = f"{prefix}_{ts}.png"
    else:
        name = f"{prefix}.png"
    return os.path.join(config.OUTPUT_FOLDER_1, name)


def process_shot(shot, ts, already_cropped):
    """Конвертация, обрезка, запись. Выполняется в фоновом потоке."""
    lvl = config.PNG_COMPRESS_LEVEL

    if already_cropped:
        # захватывали сразу только область — ничего резать не надо
        crop_img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
        crop_img.save(build_path(config.CROP_IMG_NAME, ts), "PNG", compress_level=lvl)
        return

    full_img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")

    box = (
        config.CROP_X,
        config.CROP_Y,
        config.CROP_X + config.CROP_WIDTH,
        config.CROP_Y + config.CROP_HEIGHT,
    )
    crop_img = full_img.crop(box)

    if config.SAVE_FULL:
        full_img.save(build_path(config.FULL_IMG_NAME, ts), "PNG", compress_level=lvl)
    crop_img.save(build_path(config.CROP_IMG_NAME, ts), "PNG", compress_level=lvl)


def saver(q):
    """Поток-воркер: берёт кадры из очереди и пишет на диск."""
    while True:
        item = q.get()
        if item is None:
            break
        shot, ts, cropped = item
        try:
            process_shot(shot, ts, cropped)
        except Exception as e:
            print(f"Ошибка сохранения {ts}: {e}")


def main():
    time.sleep(3)
    os.makedirs(config.OUTPUT_FOLDER_1, exist_ok=True)

    already_cropped = (not config.SAVE_FULL) and config.GRAB_ONLY_CROP

    if already_cropped:
        # хватаем сразу только нужный кусок экрана
        monitor = {
            "top": config.CROP_Y,
            "left": config.CROP_X,
            "width": config.CROP_WIDTH,
            "height": config.CROP_HEIGHT,
        }
    else:
        monitor = {
            "top": 0,
            "left": 0,
            "width": config.SCREEN_WIDTH,
            "height": config.SCREEN_HEIGHT,
        }

    q = queue.Queue(maxsize=config.QUEUE_SIZE)
    threads = [
        threading.Thread(target=saver, args=(q,), daemon=True)
        for _ in range(config.SAVE_THREADS)
    ]
    for t in threads:
        t.start()

    interval =  1000 / config.SCREENSHOT_COUNT_IN_SECOND / 1000

    with mss.mss() as sct:
        print(f"Старт: {config.SCREENSHOT_COUNT} кадров, "
              f"интервал {config.SCREENSHOT_COUNT_IN_SECOND} мс")
        try:
            for i in range(config.SCREENSHOT_COUNT):
                start = time.perf_counter()

                shot = sct.grab(monitor)  # только захват — остальное уйдёт в фон
                grab_ms = (time.perf_counter() - start) * 1000

                ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                q.put((shot, ts, already_cropped))

                elapsed = time.perf_counter() - start
                print(f"[{i + 1}/{config.SCREENSHOT_COUNT}] "
                      f"захват: {grab_ms:.1f} мс, "
                      f"цикл: {elapsed * 1000:.1f} мс, "
                      f"очередь: {q.qsize()}")

                time.sleep(max(0, interval - elapsed))
        except KeyboardInterrupt:
            print("\nОстановлено пользователем.")

    q.join()  # дождаться, пока воркеры допишут всё
    for _ in threads:
        q.put(None)
    print("Готово, все файлы записаны.")


if __name__ == "__main__":
    main()