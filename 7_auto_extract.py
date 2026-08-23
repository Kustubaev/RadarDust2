import os
import glob
import cv2
import numpy as np
import config


def main():
    input_folder = config.INPUT_CALIB_FOLDER
    if not os.path.exists(input_folder):
        print(f"Ошибка: Папка '{input_folder}' не найдена.")
        return

    files = sorted(glob.glob(os.path.join(input_folder, "*.png")))
    if not files:
        print("Нет картинок для анализа.")
        return

    print("Анализ пикселей и расчет точных HSV границ (5%-95% перцентили)...\n")

    for file in files:
        frame = cv2.imread(file)
        if frame is None: continue

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # 1. Находим не-черные пиксели
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            print(f"Файл: {os.path.basename(file)} | Игрок не найден!")
            continue

        # 2. Берем самый большой блоб (игрока)
        largest = max(contours, key=cv2.contourArea)
        area = int(cv2.contourArea(largest))

        # 3. Создаем маску только для этого игрока (без фона)
        mask = np.zeros_like(gray)
        cv2.drawContours(mask, [largest], -1, 255, -1)

        # 4. Извлекаем значения H, S, V только пикселей игрока
        h_vals = hsv[mask == 255, 0]
        s_vals = hsv[mask == 255, 1]
        v_vals = hsv[mask == 255, 2]

        # 5. Считаем 5-й и 95-й перцентили (отсекают выбросы/шум)
        # Считаем 1-й и 99-й перцентили (отсекают только явный мусор)
        h_lo, h_hi = np.percentile(h_vals, [0, 99])
        s_lo, s_hi = np.percentile(s_vals, [0, 99])
        v_lo, v_hi = np.percentile(v_vals, [0, 99])

        # Средний цвет для справки
        h_mean, s_mean, v_mean = np.mean(h_vals), np.mean(s_vals), np.mean(v_vals)

        print(
            f"Файл: {os.path.basename(file)} | Площадь: {area}px | Средний HSV: ({int(h_mean)}, {int(s_mean)}, {int(v_mean)})")
        print(f"  -> Точные границы для config.py:")
        print(f"     LO = ({int(h_lo)}, {int(s_lo)}, {int(v_lo)})")
        print(f"     HI = ({int(h_hi)}, {int(s_hi)}, {int(v_hi)})")
        print("-" * 50)


if __name__ == "__main__":
    main()