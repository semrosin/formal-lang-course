# Регулярные запросы к графам. Серия 2

[Ноутбук](rpq_experiments.ipynb) содержит методику, настройку, команды и анализ. Установка и измерения в нём выключены по умолчанию. Работаем из корня репозитория.

## Подготовка после разрешения на запуск

На Linux с установленным uv (около 598 МБ архивов при первом скачивании):

```bash
mkdir -p .cache
test -x .venv-task5/bin/python || uv venv --python 3.12 .venv-task5
test -x .cache/flpq/bin/python || uv venv --python 3.12 .cache/flpq
uv pip install --python .venv-task5/bin/python -r project/task5/requirements.txt
uv pip install --python .cache/flpq/bin/python -r project/task5/download.txt
.cache/flpq/bin/python project/task5/download.py
.venv-task5/bin/python -m project.task5.data
```

В Windows запустить `powershell -ExecutionPolicy Bypass -File scripts/setup_task5.ps1`. В следующих командах заменить `.venv-task5/bin/python` на `.venv-task5\Scripts\python.exe`.

## Измерения

Подключить питание, отключить сон и закрыть ресурсоёмкие приложения. Не запускать две серии одновременно. Сначала проверить пилот. Затем запустить полную серию, если все запросы прошли проверку и хватает памяти. Время первой серии не позволяет надёжно оценить вторую.

```bash
.venv-task5/bin/python -m project.task5 run --profile pilot --resume
.venv-task5/bin/python -m project.task5 run --profile full --resume
```

Статус полной серии показывает `.venv-task5/bin/python -m project.task5 status`. Для продолжения после Ctrl+C повторить команду запуска с тем же профилем. Повторы пишутся по одному. Порог остановки процесса составляет 12 ГиБ RSS либо менее 3 ГиБ доступной памяти в системе. Контроллер опрашивает ОС каждые 100 мс, краткие пики могут пройти между проверками. При ошибке сохранить журнал и весь каталог, не смешивать данные с другим компьютером или другой версией кода.

Полная серия сохраняется в `experiments/task5/results-v2/`, пилот в `experiments/task5/pilot-v2/`. Для передачи с Linux:

```bash
tar -czf task5-results-v2.tar.gz experiments/task5/results-v2
```

## Анализ и защита

Открыть ноутбук в ядре .venv-task5. После полной серии выполнение ячеек анализа создаст таблицы, графики и файл данных для слайдов. Для пересборки PDF из каталога experiments/task5 выполнить `typst compile rpq.typ`. [Слайды](rpq.pdf) и [доклад](defense.md) до замеров описывают протокол. Для защиты нужно добавить интерпретацию полученных чисел.

В [v1](v1/) сохранены материалы предварительной серии, в [archive](archive/) её исходные данные. Для точного воспроизведения первой версии использовать коммит 1364a45. Там измерялось время на сжатых индексах, с другим Q3 и переменным числом повторов. Сравнивать пороги двух версий напрямую нельзя.
