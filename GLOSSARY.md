# Глоссарий текущей реализации

Термины относятся к текущим пакетам `src/models`, `src/agent`, `src/trainer`
и `src/loss`. Это справочник по коду, а не описание результатов обучения или
исторических snapshots. Старые конфиги и checkpoints могут иметь другой API.

## Архитектура и роли

**A3C** — несколько training workers собирают собственные rollout и передают
градиенты общей модели. `workers` — число процессов внутри одного запуска;
отдельные Slurm jobs имеют отдельные модели. Общий цикл находится в
[BaseTrainer](src/trainer/base.py), запуск процессов — в [main.py](src/main.py).

**Уровень 1 (L1)** выбирает действие Atari на каждом шаге. **Уровень 2 (L2)**
выбирает `option` — целочисленный индекс от `0` до `num_options - 1` — также
на каждом шаге. Option не задаёт фиксированную длительность: сменой считается
изменение индекса между соседними шагами. Входы actor и oracle первого уровня
дополнены detached one-hot текущей option. У каждой option своя голова внешнего
критика и своя голова внутреннего критика первого уровня; эти головы читают
признаки без one-hot, и на шаге используется голова выбранной option. Головы
второго уровня option не получают. См. [TwoLevel](src/models/two_level.py).

**Признаки `s1`, `s2`** — представления наблюдения: при стандартном входе
`[B, C, 80, 80]` их формы `[B, 64, 4, 4]` и `[B, 32, 4, 4]`.
В возвращаемом словаре `s1`/`s2` отделены от графа и служат targets.
Добавление памяти удваивает входные каналы соответствующей ветви, но oracle
по-прежнему предсказывает изменение 64- или 32-канального представления.

| Компонент | Ответственность |
| --- | --- |
| [Model](src/models/two_level.py) | Кодирует наблюдение, вычисляет головы и следующий `memory_state`; не хранит рекуррентную историю в своих атрибутах. |
| [Agent](src/agent/base.py), [TwoLevelAgent](src/agent/two_level.py) | Владеет историей, делает шаг среды, собирает rollout и plugs на границах options. |
| [Trainer](src/trainer/base.py), [TwoLevelTrainer](src/trainer/two_level.py) | Синхронизирует веса, собирает rollout, готовит bootstrap, выполняет backward/update, detach и запись метрик. |
| [Loss](src/loss/two_level.py) | Из готовых буферов вычисляет returns, targets и суммы потерь; не делает шаг среды или optimizer. |

`src/train.py` — тонкий вход с прежней шестипараметрической сигнатурой,
выбирающий существующий OneLevel или TwoLevel trainer по модели;
`src/model.py` и `src/player_util.py` сохраняют TwoLevel compatibility exports.
Вычисления находятся в пакетах, а не продублированы в этих файлах.

## Модели и доступность

В [публичном наборе моделей](src/models/__init__.py) оставлены четыре варианта,
подтверждённые доступными записями реальных запусков за октябрь–ноябрь 2026 года.
Это ограничение рассмотренного журнала, а не утверждение, что другие варианты
никогда не запускались.

| Класс | Назначение |
| --- | --- |
| `A3CRules2378OracleNoSplitSharedFutureDiffIntrinsicCritic` | Один уровень: предсказание будущего изменения shared-признаков, intrinsic critic и temporal routing. |
| `A3CRules2378NoOracleNoSplitShared` | Один уровень: actor и внешний critic на общих признаках, без oracle и intrinsic critic. |
| `A3CRules2378NoOracleNoSplitSharedDiff` | Такой же direct critic с выбором temporal inputs. |
| `A3CRules2378OracleTwoLevel` | Два уровня с options, отдельными histories, oracle и двумя critics на каждом уровне. |

Базы и mixins — части реализации, а не дополнительные публичные варианты:
`A3CRules2378OracleNoSplitEncoders`, `_IntrinsicCriticMixin`,
`_SharedFeatureDiffMixin`, `_FutureSharedDiffTargetMixin` и
`A3CRules2378OracleNoSplitSharedDiffIntrinsicCritic` сохраняют наследование в
[one_level.py](src/models/one_level.py). Общие encoder/decoder и формула памяти
находятся в [common.py](src/models/common.py).

**Активный CLI** `main.py` и `eval.py` поддерживает TwoLevel и
`A3CRules2378OracleNoSplitSharedFutureDiffIntrinsicCritic` на CPU.
Отсутствующий `model_type`, каноническое имя и исторический входной токен
`A3CRules2378OracleTwoLevelMemory` выбирают канонический TwoLevel. Другие явно
указанные модели, кроме названного FutureShared OneLevel, отклоняются;
старый токен не означает старую реализацию.
`gpu_ids` должен отсутствовать, быть пустым или содержать CPU-значение `-1`.
Для FutureShared OneLevel вход выбирает [OneLevelTrainer](src/trainer/one_level.py)
и OneLevelAgent; конфигу не нужны фиктивные поля второго уровня. Остальные
публичные OneLevel-варианты доступны программно с полным набором аргументов.

## Награды, critics, actors и oracles

**Внешняя награда** — reward среды, при сборе training rollout обрезанный до
`[-1, 1]`. **Return** — дисконтированная сумма с bootstrap в хвосте.
**Внешний critic** предсказывает return; **advantage** — target return минус
его предсказание. В L1 отдельные накопители ведутся для каждой option:
при обратном проходе уже активные options дисконтируются на каждом шаге,
а текущую награду получает только исполняемая option.

**Внешний return L2** строится по всему rollout, через смены options:
`R2 = gamma2 * R2_next + (1 - gamma) * V1`.
`V1` — внешнее значение option, которая исполнила этот шаг.

**Oracle** предсказывает изменение признаков, а не внешнюю награду.
Обычный target имеет вид `G_t = delta_s_t + gamma_oracle * detach(G_next)`;
для L2 используется `gamma_oracle2`. Oracle 1 на смене option получает plug —
предсказание старой option на границе. Oracle 2 проходит через смены options.
На терминальной границе target становится нулём сразу, без добавления локального
`delta_s`; терминальные features в буфере также нулевые. Это точное правило
[oracle_option_target](src/loss/two_level.py), не общая договорённость RL.

**Внутренняя (intrinsic) награда** — detached cosine similarity предсказания
oracle с его target, умноженная на `1 - gamma` для L1 или `1 - gamma2` для L2.
Intrinsic critic предсказывает return этой награды. Оба actors TwoLevel учатся
по detached intrinsic advantage своего уровня, плюс entropy bonus с весом
`entropy_coef`; внешний advantage непосредственно в actor loss не подставляется.
В историческом OneLevel objective actor использует сумму внешнего и включённого
intrinsic advantage. `delta_t_mode=advantage` выбирает return advantage;
режим `td` использует TD residual и накопление с `gamma * tau`.
Это отдельная формула [one_level loss](src/loss/one_level.py), а не нижний
actor TwoLevel без верхнего уровня.

**Oracle loss / `restoration_loss`** — отрицательный cosine с detached target,
умноженный на `w_restoration_loss` и detached внешний advantage: сумма advantages
L1+L2 для oracle 1, только L2 для oracle 2. Сохранённое имя `restoration` здесь
не означает восстановление пикселей. Награда intrinsic и oracle loss используют
разные пути градиента: cosine-награда detached, предсказание в oracle loss — нет.

**Суммы потерь и логи.** Loss суммируется по шагам, не усредняется по длине
rollout. Итог включает оба actors, по `0.5` от сумм внешних и внутренних value
losses, oracle loss и `kld_loss`. Сами value losses уже содержат `0.5 * error²`.
В TwoLevel `kld_loss = 0`; эта именованная колонка всё равно есть в CSV.
`policy_loss` в логах отражает L1, хотя total содержит оба actors; value-метрики
суммируют оба уровня. См. конец [compute_losses](src/loss/two_level.py).

## Три разных семейства gamma

| Параметры | Что дисконтируют |
| --- | --- |
| `gamma`, `gamma2` | Returns соответствующего уровня; также задают масштабы intrinsic rewards и `(1 - gamma) * V1` для L2. |
| `gamma_oracle`, `gamma_oracle2` | Будущие изменения признаков в targets соответствующих oracles. |
| `gamma_memory`, `gamma_memory2` | Историю признаков в memdiff соответствующего уровня. |

Эти параметры не являются aliases и не обязаны совпадать. Если `gamma_memory2`
не указан, текущие model/main/eval используют `gamma_memory` для L2.
Это fallback значения decay, а не общая история двух уровней.

**Новый двухуровневый протокол 20261206** связывает параметры предыдущим уровнем:
`gamma=gamma1`, `gamma2=gamma2`, а `gamma_memory=gamma_oracle=gamma0=0`
и `gamma_memory2=gamma_oracle2=gamma1`. Свободны только два critic discounts.
Для подготовленного TwoLevel конфига это `.875/.984375` для critics,
`0/.875` для памяти и `0/.875` для oracle targets. Исторический OneLevel
regression-конфиг отдельно сохраняет `.9375/0/0` (critic/oracle/memory).
Это правило нового протокола, а не переписывание значений прежних запусков;
общий parser продолжает читать явные поля старых конфигов.

## Память и входные режимы

**Normalized memdiff** — текущие признаки минус нормированная геометрическая
история предыдущих наблюдений. Для одного уровня обозначим признаки `z_t`,
decay памяти `g` и число ранее сохранённых наблюдений `t`:

\[
H_t = \sum_{j=0}^{t-1} g^{t-1-j} z_j,\qquad
W_t = \sum_{k=0}^{t-1} g^k,\qquad
D_t = z_t - H_t/W_t.
\]

**Raw memdiff** использует `D_raw,t = z_t - (1 - g) * H_t`, без деления на
конечную сумму весов. При первом наблюдении оба diff принудительно равны нулю:
пустую историю не делят на нулевой знаменатель. При `g = 0` на последующих
шагах оба варианта дают `z_t - z_(t-1)`, а не отсутствие памяти.
Реализация хранит масштабированную сумму и поля `w/w_prev`, а не буквально
`H_t`; эквивалентная рекуррентность описана в
[_feature_memory_diffs](src/models/common.py).

**`actor_input_mode`, `critic_input_mode`** выбирают ветви независимо.
L1 использует `shared` (`z_t`), `diff` (`z_t - z_(t-1)`), `concat` (оба вместе),
`concat_memdiff` (`z_t` и normalized diff) или `concat_memdiff_raw`.
Intrinsic critic и oracle получают actor-ветвь; внешний critic — critic-ветвь.
В L2 отдельная память подключается только в двух `concat_memdiff*` режимах;
при остальных режимах его ветвь получает `s2` без дополнительного diff.
Активные main/eval по умолчанию задают `concat_memdiff` обеим ветвям;
это отличается от общих defaults mixin при программном создании OneLevel.

**`memory_state`** — явный словарь: пять полей L1 (`prev_shared`,
`memdiff_sum`, `memdiff_count`, `memdiff_w`, `memdiff_w_prev`) и четыре L2
(`memdiff2_sum`, `memdiff2_count`, `memdiff2_w`, `memdiff2_w_prev`).
Истории независимы и при включённом memdiff обновляются на каждом реальном
наблюдении, а не только при смене option. Forward возвращает новый словарь;
Agent сохраняет его один раз за шаг. Входной словарь не изменяется на месте.

**Detach** обрывает граф тензоров после optimizer update, сохраняя значения,
счётчики и веса между rollout. Внутри rollout история сохраняет autograd-связи.
**Reset** заменяет историю на `{}` после сбора терминальных targets; следующее
наблюдение начинает новую историю. `clear_actions` очищает буферы rollout,
но не память. См. [BaseAgent](src/agent/base.py).

**Bootstrap** оценивает хвост незавершённого rollout с последней исполнявшейся
option. **Probe** на смене option оценивает закончившуюся option из состояния
памяти до текущего реального forward. Оба вызываются под `no_grad`, отбрасывают
следующую память и не добавляют наблюдение в `s_monitor`. Граница rollout поэтому
не становится искусственной границей памяти или эпизода.

## Нормализация, режим оценки и checkpoints

**RMSNorm** — опциональная нормализация shared-признаков. `use_rmsnorm`
по умолчанию `False`; явно заданный boolean учитывают main и eval.
Параметр `shared_encoder.rmsnorm.scale` существует в `state_dict` даже при
выключенном RMSNorm и тогда не получает градиентов.

**Train/eval** — отдельный вопрос от detach памяти: test-процесс сохраняет
`model.training=True` и выбирает нижнее действие greedily, но верхняя option
может сэмплироваться. Standalone [eval.py](src/eval.py) вызывает `model.eval()`:
там и option, и действие выбираются greedily; история переносится между кадрами
и сбрасывается между эпизодами.

**Checkpoint** хранит `state_dict`. Загрузка строгая: лишние/отсутствующие ключи
не пропускаются через `strict=False`. Checkpoint прежней flat master-модели
не совместим с текущей схемой без отдельной миграции; принятие исторического
`model_type` в config не меняет это ограничение.

## Запуск и runtime outputs

**Config-first helper** — общий [parallel_from_config.py](slurm_scripts/parallel_from_config.py).
Подготовленные входы эксперимента — config и сгенерированный Slurm script;
копировать отдельный launcher на каждый эксперимент не нужно.
В `[slurm]` обязательны `partition`, `time`, `cpus_per_task`; `mem` и явный
`gres` необязательны. Возможность helper описать GPU allocation не включает
GPU в текущем CPU-only training entry.

**`--env`** — отдельный аргумент с именем или абсолютным prefix Conda environment;
это не Atari-параметр `[DEFAULT] env`. Обязательный **`--conda-root`** задаёт
абсолютный prefix установки Conda с `bin/activate`, отдельно от environment.
Оба значения передаются generated job как runtime arguments и не зашиваются
в script. Генерация не требует существующей установки; submit проверяет её
activation script до создания outputs, а job проверяет его на выделенном узле.
Обязательные **`--runs-root`** и **`--logs-root`** задают абсолютные каталоги
immutable snapshots и общих логов. Submit допускает только прямой snapshot
`<runs-root>/<experiment_name>` и создаёт canonical-ссылки в
`<logs-root>/<experiment_name>/`; папки проекта не угадываются по соседним путям.
При генерации эти каталоги могут отсутствовать, дополнительных outputs нет.
**`--runs N`** — 1–10 отдельных jobs,
не число workers и не автоматический seed sweep. Без `--submit` helper только
проверяет и создаёт `slurm_scripts/our/run_from_config_X.sh`.
Submit требует отдельного разрешения и проверенного immutable snapshot;
helper не создаёт snapshot и не даёт исследовательское разрешение сам.

**Workdirs, logs, receipts** — runtime outputs, а не дополнительные launch inputs.
Изолированные `run_workdirs/<run_id>` предотвращают столкновения per-rank файлов.
Receipt сохраняет raw ответы `sbatch --parsable`, включая `;cluster`.
После partial failure нельзя повторять submit вслепую; status/cancel сверяют
с точными IDs и cluster mapping. Старый `batch_cancel.py` пропускает suffixed IDs.
Полный текущий порядок запуска, сохранения provenance и работы с результатами —
в [AGENTS.md](AGENTS.md); примеры прежних launchers в README не заменяют его.
