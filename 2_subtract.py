import os
import glob
import time

import cv2
import numpy as np
import mss

import config


def get_frames_from_disk():
    """
    Режим 1: Чтение уже сохраненных PNG-скринов из папки.
    Возвращает генератор (имя_файла, numpy_массив_BGR).
    """
    # Ищем все png файлы в папке ввода
    input_folder = config.INPUT_FRAMES_FOLDER
    if not os.path.exists(input_folder):
        print(f"Ошибка: Папка '{input_folder}' не найдена.")
        return

    files = sorted(glob.glob(os.path.join(input_folder, "*.png")))
    print(f"Найдено кадров для обработки: {len(files)}")

    for file in files:
        # cv2.imread читает в формате BGR, что нам и нужно
        frame = cv2.imread(file)
        if frame is not None:
            yield os.path.basename(file), frame


def get_frames_from_ram():
    # будем получать из sreener.py
    pass



def subtract_background(background: np.ndarray, frame: np.ndarray) -> np.ndarray:
    """
    Вычитает фон из кадра. Возвращает кадр, где фон абсолютно черный,
    а игрок сохраняет свои оригинальные цвета.
    """
    # 1. Получаем абсолютную разницу между кадром и эталоном
    diff = cv2.absdiff(frame, background)

    # 2. Переводим разницу в оттенки серого для создания маски
    gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

    # 3. Бинаризация: всё что выше порога -> 255 (белый), всё что ниже -> 0 (черный)
    _, mask = cv2.threshold(
        gray_diff,
        config.DIFF_THRESHOLD,
        255,
        cv2.THRESH_BINARY
    )

    # 4. Морфологические операции для очистки маски от мелкого шума
    kernel = np.ones((config.MORPH_KERNEL_SIZE, config.MORPH_KERNEL_SIZE), np.uint8)
    # MORPH_OPEN удаляет мелкие точки (эрозия + дилатация)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    # MORPH_CLOSE закрывает мелкие дырки внутри игрока (дилатация + эрозия)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # 5. Накладываем маску на оригинальный кадр
    # bitwise_and оставит пиксели игрока нетронутыми, а фон сделает черным
    result = cv2.bitwise_and(frame, frame, mask=mask)

    return result


def main():
    # Загружаем эталонную (пустую) карту
    if not os.path.exists(config.REFERENCE_MAP_PATH):
        print(f"Ошибка: Эталонная карта '{config.REFERENCE_MAP_PATH}' не найдена.")
        return

    # Читаем фон (убедимся, что он того же размера, что и кадры)
    background = cv2.imread(config.REFERENCE_MAP_PATH)
    print(f"Загружена эталонная карта: {config.REFERENCE_MAP_PATH} (размер: {background.shape})")

    # Создаем папку для результатов
    os.makedirs(config.OUTPUT_FRAMES_FOLDER, exist_ok=True)

    # =====================================================================
    # ПЕРЕКЛЮЧАТЕЛЬ ИСТОЧНИКА ДАННЫХ
    # Раскомментируй нужный вариант и закомментируй другой:

    # ВАРИАНТ 1: Чтение готовых PNG из папки (для калибровки)
    frames_generator = get_frames_from_disk()

    # ВАРИАНТ 2: Чтение напрямую из RAM (будущий live-режим)
    # frames_generator = get_frames_from_ram()
    # =====================================================================

    processed_count = 0
    for filename, frame in frames_generator:
        # Проверка совпадения размеров (защита от ошибок конфига)
        if frame.shape != background.shape:
            print(f"Ошибка: Размер кадра {frame.shape} не совпадает с фоном {background.shape}!")
            break

        # Вычитаем фон
        result_frame = subtract_background(background, frame)

        # Сохраняем результат
        output_path = os.path.join(config.OUTPUT_FRAMES_FOLDER, filename)
        cv2.imwrite(output_path, result_frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])

        processed_count += 1
        if processed_count % 20 == 0:
            print(f"Обработано {processed_count} кадров...")

    print(f"\nГотово! Успешно обработано и сохранено: {processed_count} кадров.")
    print(f"Результаты лежат в папке: {config.OUTPUT_FRAMES_FOLDER}")


if __name__ == "__main__":
    main()