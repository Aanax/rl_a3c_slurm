# Запуск rl_a3c_slurm на kiae

Вычисления и проверки environment выполняются на `kiae`; локально допустима
подготовка исходников и документации. Этот файл описывает запуск через общий
helper, а не разрешает новый исследовательский запуск. До submit нужны согласованные
протокол, ресурсы/бюджет, независимое review точных версий и свежие целевые проверки.

## Входы и параметры

Для нового эксперимента использовать один идентификатор `X` в config,
`experiment_name`, snapshot, generated Slurm script, логах и receipt.
Подготовить `configs/run_config_X.ini` и использовать общий
`slurm_scripts/parallel_from_config.py`; отдельный parallel launcher не создавать.

В `[slurm]` явно задать `partition`, `time`, `cpus_per_task`; не угадывать
ресурсы по workers или старому шаблону. `mem` необязателен. Для GPU явно задать
`gres = gpu:COUNT` или `gpu:TYPE:COUNT`, покрывающий наибольший локальный индекс
из `[DEFAULT] gpu_ids`. Training-параметры остаются в `[DEFAULT]`.

Conda environment передавать отдельно через `--env`: имя или абсолютный prefix.
Абсолютный prefix установки Conda передавать обязательным `--conda-root`;
активация выполняется через `<conda-root>/bin/activate`. Это отдельный путь
от environment prefix. Пути с пробелами заключать в shell quotes. Не путать
`--env` с Atari `[DEFAULT] env` и не зашивать environment или установку Conda
в INI или generated script. Оба значения передаются job как runtime arguments:
`ENV RUN_ID CONDA_ROOT`.

Каталоги размещения также передавать явно: обязательный `--runs-root` задаёт
абсолютный родительский каталог immutable snapshots, а `--logs-root` — абсолютный
каталог общих ссылок на логи. Имена проекта и родительской папки snapshots
произвольны; значений по умолчанию, зависящих от машины, нет. Общие логи попадут
в `<logs-root>/X/`. Для `scripts/plot_trainings.sh` этот root должен совпадать
с `${REMOTE_ROOT}/logs`; само `REMOTE_ROOT` можно передать reader-скрипту извне.

## Подготовка и submit

```bash
python3 slurm_scripts/parallel_from_config.py configs/run_config_X.ini \
  --runs-root /absolute/path/to/snapshots --logs-root /absolute/path/to/project/logs \
  --conda-root /absolute/path/to/conda --env goarl_old --runs 10
```

Без `--submit` helper только генерирует и проверяет shell syntax одного файла
`slurm_scripts/our/run_from_config_X.sh`. Он не создаёт runtime workdirs, log links
или receipt. Повторно использовать существующий script можно только при
byte-identical content; изменённый файл не перезаписывается.
На стадии генерации установка Conda может отсутствовать. Перед `--submit`
helper проверяет наличие читаемого `<conda-root>/bin/activate` до создания runtime
outputs; generated job повторяет эту проверку на выделенном узле.
Каталоги `--runs-root` и `--logs-root` на стадии генерации также могут отсутствовать:
helper не создаёт их и не зашивает в generated script.

После разрешения запуска указать config внутри проверенного immutable
`<runs-root>/X` snapshot и повторить команду с `--submit`. Разрешён только прямой
дочерний snapshot этого root с именем `experiment_name`; разрешение symlinks не
должно уводить snapshot за его пределы. Helper не создаёт и не развёртывает code
snapshot. Сверить точные hashes source/config/env JSON,
включая dirty/untracked содержимое: одного Git HEAD недостаточно. Generated job
проверяет эти inputs перед обучением и вызывает `src/main.py CONFIG_PATH RUN_ID`.
Не запускать direct sbatch или ad hoc loops вместо общего helper.

Текущий `src/main.py` поддерживает TwoLevel, исторический FutureShared OneLevel
и прямой NoOracle OneLevel на CPU. Параметр `gpu_ids` может отсутствовать,
быть пустым или содержать `-1`. Возможность helper указать GPU resources не включает CUDA в
этом entry point; явный GPU config отклоняется до запуска workers.

`--runs` задаёт 1–10 независимых jobs, а не workers внутри job. Seeds/workers
не меняются при повторении: положительный seed фиксирован, parallel_id не является
seed offset. Для seed sweep нужен отдельно согласованный mapping run → seed → config.

## Соответствие gamma уровням

Для нового двухуровневого протокола свободны только critic discounts уровней:
`gamma = gamma1` и `gamma2 = gamma2`. Память и oracle уровня используют discount
предыдущего уровня: `gamma_memory = gamma_oracle = gamma0`,
`gamma_memory2 = gamma_oracle2 = gamma1`. Концептуальный `gamma0 = 0` по умолчанию
соответствует одношаговому горизонту среды; отдельный CLI-параметр не добавляется.
Не подбирать эти четыре поля независимо от указанного соответствия.
Конфиг OneLevel от 20261206 — отдельно обозначенная историческая regression
с `gamma = 0.9375`, `gamma_oracle = gamma_memory = 0`; это не второй вариант
нового двухуровневого протокола.

## Runtime outputs и receipts

Submit создаёт изолированные `run_workdirs/<run_id>` с `logs/<X>`,
`trained_models`, `mytask_logs` и symlink `configs` на snapshot. Canonical reward logs
в `<logs-root>/X/` связаны с этими workdirs. Их путь не должен пересекаться с receipt
или `run_workdirs`. Это runtime outputs, не дополнительные launch inputs.

Receipt `run_ids_X.txt` сохраняет точные raw ответы `sbatch --parsable`, включая
`;cluster`. Проверять отсутствие receipt, workdirs и canonical logs, включая
symlinks; не переиспользовать X с существующими outputs. При partial failure или
непонятном ответе scheduler сохранить receipt, проверить фактические job IDs/status
и не повторять submit вслепую, не удалять guards и не угадывать IDs.

Status/logs/cancel разрешать по точным IDs и cluster mapping текущего receipt.
Старый `batch_cancel.py` пропускает suffixed IDs и не является универсальным parser.
Состояние R само по себе не подтверждает здоровье: проверить прогресс episode/reward
и отсутствие worker tracebacks в соответствующих logs.

## Исходники и результаты

Синхронизировать только проверенные source/config/scripts, без `--delete`, сохраняя
независимые remote edits. Не переносить cluster-generated logs/checkpoints/results
на laptop и не заливать их обратно. После submit code/config snapshot не изменять; исправленный
запуск получает новый X. Исторические launcher/config/snapshot сохранять как evidence.
Commit/push, deployment и дополнительные запуски не следуют автоматически из просьбы
подготовить config или generated script.

## Построение графиков

Для визуализации результатов экспериментов использовать
существующие функции из `graphics_utils/plot_utils.py`.

### Загрузка и обработка данных

- `get_log_df` — загрузка лога отдельного запуска.
- `get_mean_stats_df` — агрегация статистики нескольких запусков.
- `get_mean_interpolated_stats_df` — интерполяция результатов
  на общую сетку шагов и вычисление среднего по запускам.
  Возвращает `new_x, new_y, runs, interp_funcs`.
- `load_monitor_losses` — загрузка значений функций потерь.
- `load_monitor_cosines` — загрузка косинусных сходств.

### Визуализация

- `draw_mean_with_std` — средняя кривая с полосой стандартного
  отклонения между запусками.
- `draw_mean_and_runs` — средняя кривая и отдельные запуски.
- `draw_meanIntep_and_runs` — средняя интерполированная кривая
  и отдельные запуски.
- `draw_meanIntep_with_colored_runs` — интерполированные кривые
  отдельных запусков с цветовым выделением.
- `plot_monitor_losses` — графики функций потерь.
- `plot_monitor_cosines` — графики косинусных сходств.

Все шесть функций рисования принимают необязательные `comment=None` и
`horizontal_grid=False` в конце сигнатуры. Например,
`draw_mean_with_std(mean, runs, new_x, comment="10 запусков\nПолоса ±1 σ", horizontal_grid=True)`.
Комментарий размещается под графиком и подписью оси X, выравнивается слева
и поддерживает переносы строк. Повторный вызов с комментарием на той же
фигуре заменяет прежний текст, вызов с `comment=None` сохраняет его.
При `horizontal_grid=True` сетка проходит только по основным делениям Y
позади данных, вертикальные линии отключаются. Чтобы получить такую сетку
при наложении нескольких кривых, передавать флаг в последний вызов рисования.
`draw_mean_and_runs` принимает DataFrame, но рисует через Matplotlib, чтобы
повторное наложение кривых сохраняло настройки сетки. pandas используется
для загрузки и обработки данных.

### Правила

- Перед построением графиков изучить существующие функции
  и примеры их использования в проекте.
- Переиспользовать существующие функции обработки данных
  и визуализации.
- Не дублировать существующую логику парсинга, интерполяции,
  сглаживания, агрегации и отрисовки.
- Сохранять принятый в проекте стиль визуализации.
- Если существующей функциональности недостаточно, предпочитать
  минимальное расширение существующих функций.
