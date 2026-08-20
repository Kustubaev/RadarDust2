"""CLI: fullshot (whole screen to PNG) and record (series of ROI frames)."""
# ^ докстринг: модуль командной строки с двумя командами — fullshot (весь экран
#   в один PNG) и record (серия кадров ROI)

from __future__ import annotations
# ^ PEP 563: аннотации типов не вычисляются при импорте — синтаксис
#   `list[str] | None` работает на любой поддерживаемой версии Python

import argparse
# ^ argparse — стандартная библиотека для разбора аргументов командной строки

from minimap_tracker.capture import ScreenCapture, record_frames, save_image
# ^ импортируем из модуля захвата: класс ScreenCapture, функцию записи серии
#   кадров record_frames и функцию сохранения кадра save_image


def _add_roi_args(p: argparse.ArgumentParser) -> None:
    # ^ вспомогательная функция: добавляет к парсеру p четыре обязательных
    #   аргумента прямоугольника ROI; ничего не возвращает
    p.add_argument("--x", type=int, required=True, help="ROI left edge")
    # ^ --x: левый край ROI; целое число; обязательный аргумент
    p.add_argument("--y", type=int, required=True, help="ROI top edge")
    # ^ --y: верхний край ROI; целое число; обязательный аргумент
    p.add_argument("--w", type=int, required=True, help="ROI width")
    # ^ --w: ширина ROI; целое число; обязательный аргумент
    p.add_argument("--h", type=int, required=True, help="ROI height")
    # ^ --h: высота ROI; целое число; обязательный аргумент


def build_parser() -> argparse.ArgumentParser:
    # ^ собирает и возвращает настроенный парсер аргументов
    parser = argparse.ArgumentParser(prog="minimap_tracker")
    # ^ базовый парсер; prog — имя программы в справке (--help),
    #   без него показывалось бы имя файла cli.py
    sub = parser.add_subparsers(dest="command", required=True)
    # ^ добавляем подкоманды (как в `git commit`): выбранная команда
    #   сохранится в args.command; required=True — вызов без команды = ошибка

    sub.add_parser("fullshot", help="capture the whole screen").add_argument(
        "-o", "--output", default="fullscreen.png"
    )
    # ^ команда fullshot: снимок всего экрана; add_argument цепляется сразу
    #   к созданному под-парсеру; флаг -o/--output задаёт имя выходного файла
    #   (по умолчанию fullscreen.png)

    p_rec = sub.add_parser("record", help="record a series of ROI frames")
    # ^ команда record: запись серии кадров области ROI
    _add_roi_args(p_rec)
    # ^ добавляем ей аргументы --x/--y/--w/--h (одинаковые для всех команд)
    p_rec.add_argument("-n", "--count", type=int, default=100)
    # ^ количество кадров; по умолчанию 100
    p_rec.add_argument("--interval-ms", type=int, default=100)
    # ^ интервал между кадрами в миллисекундах; по умолчанию 100
    p_rec.add_argument("-o", "--output-dir", default="frames")
    # ^ выходной каталог для кадров; по умолчанию ./frames

    return parser
    # ^ возвращаем готовый парсер


def main(argv: list[str] | None = None) -> int:
    # ^ главная функция CLI; argv — список аргументов (None = взять sys.argv);
    #   возвращает код возврата процесса (0 = успех)
    args = build_parser().parse_args(argv)
    # ^ разбираем аргументы; результат — объект с полями command, x, y, w, h…

    if args.command == "fullshot":
        # ^ ветка команды fullshot — единичный снимок всего экрана
        with ScreenCapture() as cap:
            # ^ открываем захват экрана; закрытие — автоматически при выходе из with
            frame = cap.grab_full()
            # ^ снимаем весь экран одним кадром
            size = cap.screen_size
            # ^ запоминаем размер экрана сейчас — после закрытия cap он недоступен
        save_image(args.output, frame)
        # ^ (уже вне with, ресурсы освобождены) пишем кадр в файл args.output
        print(f"saved {args.output} ({size[0]}x{size[1]})")
        # ^ сообщение: путь и размеры сохранённого снимка (ширина x высота)

    elif args.command == "record":
        # ^ ветка команды record — серия кадров ROI с интервалом
        with ScreenCapture() as cap:
            # ^ открываем захват экрана один раз на всю запись
            record_frames(
                cap,  # объект захвата экрана
                (args.x, args.y, args.w, args.h),  # ROI, собранный из аргументов CLI
                args.count,  # количество кадров (-n/--count)
                args.output_dir,  # выходной каталог (-o/--output-dir)
                args.interval_ms,  # интервал между кадрами (--interval-ms)
            )
            # ^ запускаем цикл записи кадров
    return 0
    # ^ код возврата 0 — команда выполнена успешно


if __name__ == "__main__":
    # ^ блок выполняется только при запуске файла напрямую, не при импорте
    raise SystemExit(main())
    # ^ запускаем main() и превращаем её код возврата в код выхода процесса
