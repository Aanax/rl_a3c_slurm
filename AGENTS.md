# Работа с экспериментами rl_a3c_slurm

Эти инструкции применяются к подготовке конфигов, запуску, проверке и сравнению экспериментов.
Обязательный результат каждого нового эксперимента — код ячеек для графика в notebook,
даже если обучение ещё не началось или данные пока отсутствуют.

## Полномочия и передача работы

Полномочия, роли и общие ограничения — в глобальном `~/.codex/AGENTS.md`.

## Карточка и идентичность эксперимента

Перед подготовкой зафиксировать короткую карточку:

- цель/гипотеза, baseline и изменяемый фактор;
- invariants, environment, список seeds и splits, если они применимы;
- число повторов `N` отдельно от `workers` внутри одного запуска;
- метрика, лимит шагов, cutoff для анализа, условия остановки и ресурсный бюджет.

Не придумывать недостающие значения. Значения существующего шаблона допустимы только
как явно названное предположение; число повторов не заменяет список seeds.
Порог остановки с проверкой `>` может дать превышение лимита; учитывать это в сравнении.

Назначить новый идентификатор `X` и использовать его согласованно в
`configs/run_config_X.ini`, launcher/runner snapshot, `experiment_name`, receipt,
каталоге логов и notebook labels. Не переиспользовать `X` с существующими outputs.
Записать абсолютный путь snapshot, ref/HEAD и точную идентичность содержимого кода и конфигов,
включая dirty/untracked изменения: одного HEAD недостаточно.

Авторизация запуска и учёт бюджета — по глобальному `~/.codex/AGENTS.md`.

## Подготовка конфигов и snapshot

1. Копировать ближайшие актуальные config, launcher и runner; проследить реальные аргументы
   и пути до `src/main.py`. README и старые shell-файлы могут описывать другой протокол.
2. Проверить параметры через parser `[DEFAULT]` в `src/main.py`, а `model_type` через
   `getattr(model, args.model_type)` и `src/model/__init__.py`. CLI позиционный:
   `python src/main.py CONFIG_PATH PARALLEL_ID`.
3. Менять только заявленный фактор. Изменение модели, обучения или evaluation
   явно включать в карточку и review.
4. Предпочитать существующий snapshot/run_workdirs pattern для новых повторов.
   Способ создания snapshot выяснять по актуальной задаче; не изобретать отсутствующий helper.
   После submit snapshot кода и конфигов неизменяем; исправленный запуск получает новый `X`.
5. Синхронизировать исходники с исключением outputs, без `--delete`.
   Commit и push не следуют автоматически из просьбы подготовить или запустить эксперимент.

Особенности seeds: положительный `seed` фиксирован, `seed=0` выбирается случайно;
`parallel_id` не добавляет смещение к seed, train workers используют `seed + rank`.
Повторы с одним seed не являются испытаниями на разных seeds.
Текущий launcher разделяет один config между повторами. Для seed sweep подготовить
явное соответствие run → seed → config и проверяемый способ его передачи;
не утверждать, что смена `parallel_id` реализует sweep.

Актуальный пример трио на 2026-10-06:

- `configs/run_config_oracle_shared_future_intrinsic_concat_1worker_restoration_0_gamma_0p9_20261006.ini`
- `slurm_scripts/our/parallel_oracle_shared_future_intrinsic_concat_1worker_restoration_0_gamma_0p9_20261006.sh`
- `slurm_scripts/our/run_one_run_oracle_shared_future_intrinsic_concat_1worker_restoration_0_gamma_0p9_20261006.sh`

Это пример для сверки, а не универсальные defaults: `seed=1`, `workers=1`,
`gpu_ids=-1`, `PongNoFrameskip-v4`, `total_steps_stop=15000000`;
CPU partition `hpc5-el7-3d`, 4 CPU, 72 часа. Launcher принимает `N` от 1 до 10
и при отсутствии аргумента выбирает 10. Требование GPU из этого шаблона не следует.
Старые `parallel_oracle_runner.sh`/`run_one_run_oracle.sh` используют общий cwd,
runner arguments `RUN_ID CONFIG_PATH` и 2 GPU; не смешивать их с snapshot-протоколом.

## Проверки и запуск

До submit подготовить config, launcher, runner и notebook-ячейки.
Запросить независимое review точных версий и свежие целевые проверки:
parser/model/CLI, shell syntax (`bash -n`), пути и изоляцию outputs,
валидность notebook JSON и ячеек. Проверки выполняет назначенный execution contact.
Вычисления, environment checks и тесты выполнять на `kiae` в `goarl_old`;
локально допустимы проверки документации и статики.
Отдельно проверить авторизацию и бюджет; успешный preflight их не заменяет.

Шаблон команды на `kiae`, из зафиксированного snapshot:
`bash slurm_scripts/our/parallel_<X>.sh <N>`.
Перед выполнением подставить реальные значения: угловые скобки обозначают placeholders.

В snapshot-протоколе launcher передаёт runner аргументы `SNAPSHOT_ROOT RUN_ID`,
создаёт `run_workdirs/<run_id>` с отдельными `logs/<X>`, `trained_models`, `mytask_logs`
и symlink `configs` на конфиги snapshot. Runner активирует `goarl_old` и вызывает
`src/main.py CONFIG_PATH RUN_ID` из workdir.
Receipt — `run_ids_<X>.txt` внутри snapshot; сохранять точный ответ `sbatch --parsable`
для каждого submit, включая возможный cluster suffix. Не угадывать и не извлекать IDs
произвольным поиском чисел; `batch_cancel.py` не считать универсальным receipt parser.

Проверять отсутствие receipt, workdirs и canonical logs, включая symlinks:
текущий launcher отказывается повторно использовать их.
При частичном submit записать уже выданные IDs и состояние каждого job;
не повторять launcher вслепую, не удалять защитные пути и не отменять посторонние jobs.
Cancellation допускается только по точным IDs в разрешённом scope.

Проверять свежие `squeue`, `sacct` и реальные stdout/stderr/training logs.
Состояния `R` или `COMPLETED` недостаточно: `main.py` делает join без проверки
exit codes дочерних процессов. Нужны корректные аргументы, прогресс обучения
и проверка ошибок/tracebacks. Логи runner: `mytask_logs/slurm-<job_id>.out`,
`.err` и `mytask_logs/mytask.log.<SLURM_JOBID>` внутри каждого workdir.

## Обязательные notebook-ячейки и графики

Для каждого нового `X` добавить исполняемый код в `plot_trainings_oracle_result.ipynb`
до запуска, используя существующие imports и wrappers notebook из `graphics_utils.plot_utils`.
Не очищать и не переписывать посторонние ячейки. Screenshot или график в чате
не заменяет код в notebook. Новые code cells: уникальный id, execution_count=null, outputs=[].

Использовать буквальный pattern `nameN` / `noentN`: отдельная ячейка на вариант с
`get_mean_interpolated_stats_df_wrapper` и `draw_meanIntep_with_colored_runs_wrapper`,
затем сравнение через `draw_mean_with_std_wrapper` на общем `ax`.
Canonical logs: `/s/ls4/users/dartl0l/goarl/rl_a3c_slurm/logs/<X>/`;
там только symlinks на reward logs, поэтому унаследованный `log_prefix=''` подходит.
Без запроса пользователя не добавлять guards, циклы, собственную загрузку/фильтрацию,
срезы, masks, tempfiles, новые helpers или альтернативные defaults.

Передавать `verbose=verbose` и `min_frames_in_log_to_use_it=2_000_000`;
остальные defaults наследуются: `target_value='reward_mean_10'`, `num_points=500`,
`default_r=-21`, interpolation/extrapolation и NaN fill существующего helper.
`reward_mean_10` — средняя награда за последние 10 эпизодов; `reward_mean` — cumulative mean.
`frames_total` включает train + test wrapped steps, а не raw frames среды.
Labels содержат изменяемые параметры, seed и included/requested counts из `len(noentN[2])`.
Оси: `Frames` и `Mean reward (last 10 episodes)`.
Полоса `draw_mean_with_std_wrapper` — `np.std` по runs, не confidence interval;
10 повторов с seed 1 показывают same-seed variability, а не независимые seed trials.
Сравнивать варианты и baseline при одинаковых правилах.

Исполняемый пример после существующих imports, wrappers и `verbose` notebook
(`N` и `M` — суффиксы переменных двух вариантов):

```python
nameN = 'oracle_shared_future_intrinsic_shared_1worker_gamma_0p9_restoration_0_20261010'

noentN = get_mean_interpolated_stats_df_wrapper(
    f'/s/ls4/users/dartl0l/goarl/rl_a3c_slurm/logs/{nameN}/',
    verbose=verbose,
    min_frames_in_log_to_use_it=2_000_000,
)

draw_meanIntep_with_colored_runs_wrapper(
    *noentN,
    label=f'Shared S_t, future shared delta, gamma=0.9, gamma_restoration=0, seed 1 ({len(noentN[2])}/10 runs)',
    colormap='rainbow',
    alpha=.8,
)

nameM = 'oracle_shared_future_intrinsic_shared_1worker_gamma_0p9_restoration_0p9_20261010'

noentM = get_mean_interpolated_stats_df_wrapper(
    f'/s/ls4/users/dartl0l/goarl/rl_a3c_slurm/logs/{nameM}/',
    verbose=verbose,
    min_frames_in_log_to_use_it=2_000_000,
)

draw_meanIntep_with_colored_runs_wrapper(
    *noentM,
    label=f'Shared S_t, future shared delta, gamma=0.9, gamma_restoration=0.9, seed 1 ({len(noentM[2])}/10 runs)',
    colormap='rainbow',
    alpha=.8,
)

# В отдельной ячейке сравнения:
ax = draw_mean_with_std_wrapper(
    *noentN,
    label=f'Shared S_t, future shared delta, gamma=0.9, gamma_restoration=0, seed 1 ({len(noentN[2])}/10 runs)',
    col='orange',
    alpha=.3,
)

draw_mean_with_std_wrapper(
    *noentM,
    label=f'Shared S_t, future shared delta, gamma=0.9, gamma_restoration=0.9, seed 1 ({len(noentM[2])}/10 runs)',
    col='green',
    alpha=.3,
    ax=ax,
)

plt.xlabel('Frames')
plt.ylabel('Mean reward (last 10 episodes)')
plt.legend()
```

Когда нужны losses/cosines, добавить код в `plot_trainings_oracle_result_losses.ipynb`
через `plot_monitor_losses`/`plot_monitor_cosines`. Читать monitor files из
`run_workdirs/<run_id>/logs/<X>`: `losses_rank<rank>.csv`,
`cosine_const_rank<rank>.csv`, `s_monitor_<env>_rank<rank>_game<game>.pkl`.
Не искать их в canonical reward symlinks.
Проверить notebook JSON/ячейки; при доступных данных и environment проверить реальную отрисовку.
Отсутствие данных или невыполненную проверку явно отметить; не заявлять, что график уже построен.

## Отчёт и выводы

Кратко разделить «подготовлено» и «запущено»; привести identity snapshot/code/config,
host, точные job IDs, бюджет, фактическое здоровье jobs, included/requested counts
и ссылки на config, launcher, notebook и полученные artifacts.
Указать свежие проверки и невыполненные проверки. Выводы ограничить имеющимися данными;
научные выводы требуют независимого audit с учётом invariants, seeds/splits,
метрик и stop rules. Новые сервисы, TensorBoard и report framework без запроса не добавлять.
