from minimap_tracker.cli import main
# ^ импортируем главную функцию командной строки из модуля minimap_tracker.cli

if __name__ == "__main__":
    # ^ файл запущен как `python -m minimap_tracker`, а не импортирован другим модулем
    raise SystemExit(main())
    # ^ выполняем main(); её код возврата (0/ошибка) становится кодом выхода процесса
