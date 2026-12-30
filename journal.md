# Журнал — final_project (Titanic → House Prices)

Отдельно от кода. Сюда: что пробовал, какой скор, вывод.  
Из [Порядок работы.md](./Порядок%20работы.md): гипотеза → **CV** → **LB** (лидерборд Kaggle).

Справочник (теория): [d.3.28.9 Кросс-валидация и early stopping у бустингов](../conspects_ml/d.Машинное%20обучение/d.3%20Classic%20ML/d.3.28%20Градиентный%20бустинг/примеры/d.3.28.9%20Кросс-валидация%20и%20early%20stopping%20у%20бустингов.md) — зачем при K-fold у бустинга внутренний eval и внешний CV-фолд.

---

## Сейчас (to-do)

Отмечай по мере движения; лишнее вычеркни.

- [x] Kaggle: принять правила Titanic
- [x] EDA: первый проход + **итоговые выводы** в `EDA.ipynb`
- [x] Журнал: первая строка в таблице Solution (бейзлайн)
- [x] `config` + `main.py` + CV + бейзлайн
- [x] Первый сабмит на Kaggle (проверить пайплайн)
- [x] KNN в `main` + scaler; CV и LB
- [x] KNN: `k=15` → `titanic_knn_v2` (CV/LB в таблице)
- [x] KNN: `weights=distance` → v3 (LB хуже v2)
- [x] Hold-out vs 5-fold CV (logreg, отдельные прогоны) — чеклист §3
- [x] Сравнение CV: logreg 5-fold vs 10-fold
- [x] **Kaggle LB:** `titanic_lgbm_v3.csv` (#27) **0.77272**, `titanic_xgb_v1.csv` (#28) **0.77751** (28.12)
- [x] MLP / DNN: `dnn/dnn_titanic` §8–9 (v1–v3, journal #29–#31; лучший LB **0.74401** v2)
- [ ] …дальше по [чеклисту](./Final%20Project%20Checklist%20—%20Notion.md) (House Prices, ансамбли, …)
- [x] **§2.5:** выбросы Fare в EDA; QT/Robust на logreg — LB **0.75358** (= v2); в `main` сырой Fare. Код эксперимента: [commit `f252e0b`](https://github.com/ivanvaluchevalex1996/final_project/commit/f252e0b).

**Фокус на этой неделе (одна строка):**  
_Classic ⭐ **0.78468** (catboost_v3); MLP лучший **0.74401** (v2 ES); дальше — House Prices / README_

---

## Таблица Solution

Одна строка = один осмысленный run. Новые строки добавляй **в блок своей модели** (`MODEL` в config).

**experiment** = `{COMPETITION}_{MODEL}_{EXPERIMENT_TAG}`. **#** в таблице — сквозной номер run (для ссылок); при добавлении увеличивай.

**Сводка LB (Titanic):** ⭐ **0.78468** — `catboost_v3`; **0.78229** — `catboost_v2`; **0.77751** — `tree_v2`, `rf_v1`, `gbm_v1`, `tree_v3_cat_ordinal`, **`xgb_v1`**; **0.77272** — `catboost_v1`, `rf_v2`, `lgbm_v3`; logreg **0.75358**; лучший KNN **0.76076** (v2).

**⭐** в колонке LB — лучший public score на соревновании на данный момент.

### Бейзлайн (`MODEL=dummy`)

| # | дата | сорев | experiment | файл сабмита | гипотеза / что изменил | фичи | CV | LB | комментарий |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 18.12 | Titanic | `titanic_dummy_v1` | `titanic_baseline_v1.csv` | DummyClassifier most_frequent | Pclass, Fare, Age, Alone, Sex, Embarked | 0.6162 | **0.62200** | нижняя планка; CV ≈ LB |

### Логистическая регрессия (`MODEL=logreg`)

| # | дата | сорев | experiment | файл сабмита | гипотеза / что изменил | фичи | CV | LB | комментарий |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 18.12 | Titanic | `titanic_logreg_v1` | `titanic_baseline_v1.csv` | imputer+OHE, Alone; holdout + **5-fold** (два прогона) | те же | holdout **0.7709**, CV **0.7857** (5-fold) | **0.75358** | первый logreg; LB ≈ CV −0.03 |
| 4 | 18.12 | Titanic | `titanic_logreg_v2` | `titanic_logreg_v2.csv` | **10-fold** + holdout 20% (разные `VALIDATION_MODE`) | те же | holdout **0.7709**, CV **0.7856** (10-fold) | **0.75358** | сабмит один; LB не зависит от режима валидации |
| 13 | 20.12 | Titanic | `titanic_logreg_v2_cat_ohe` | `titanic_logreg_v2_cat_ohe.csv` | §2.4: `CAT_ENCODING=ohe`; **10-fold** | те же | **0.7856** | **0.75358** | = logreg v2 |
| 14 | 20.12 | Titanic | `titanic_logreg_v2_cat_ordinal` | `titanic_logreg_v2_cat_ordinal.csv` | §2.4: `CAT_ENCODING=ordinal`; **10-fold** | те же | **0.7856** | **0.75358** | CV и LB = OHE; ordinal не берём |
| 18 | 20.12 | Titanic | `titanic_logreg_v4_fare_log1p` | `titanic_logreg_v4_fare_log1p.csv` | §2.5: log1p только Fare | те же | **0.7867** | **0.75358** | LB = logreg v2 |
| 19 | 20.12 | Titanic | `titanic_logreg_v4_fare_clip_p99` | `titanic_logreg_v4_fare_clip_p99.csv` | §2.5: clip p99 только Fare | те же | **0.7867** | **0.75837** | лучший **logreg** на LB (+0.005 vs v2) |
| 20 | 21.12 | Titanic | `titanic_logreg_v4_fare_robust` | `titanic_logreg_v4_fare_robust.csv` | §2.5: RobustScaler только Fare | те же | **0.7856** | **0.75358** | LB = logreg v2; прироста нет |
| 21 | 21.12 | Titanic | `titanic_logreg_v4_fare_quantile` | `titanic_logreg_v4_fare_quantile.csv` | §2.5: QuantileTransformer только Fare | те же | **0.7890** | **0.75358** | CV↑, LB = v2; clip #19 лучше на LB |

### KNN (`MODEL=knn`, scaler на num)

| # | дата | сорев | experiment | файл сабмита | гипотеза / что изменил | фичи | CV | LB | комментарий |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 18.12 | Titanic | `titanic_knn_v1` | `titanic_knn_v1.csv` | k=5, uniform, minkowski; **5-fold** | те же | 0.8002 | **0.75598** | другое K fold vs v2 — сравнивать осторожно |
| 5 | 18.12 | Titanic | `titanic_knn_v2` | `titanic_knn_v2.csv` | k=15, uniform; **10-fold** | те же | 0.7968 | **0.76076** | лучший KNN на LB |
| 8 | 19.12 | Titanic | `titanic_knn_v3` | `titanic_knn_v3.csv` | k=15, **weights=distance** (vs v2) | те же | 0.7968 | **0.72727** | CV как v2, LB −0.033; §4.3 |

### Решающее дерево (`MODEL=tree`)

| # | дата | сорев | experiment | файл сабмита | гипотеза / что изменил | фичи | CV | LB | комментарий |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 6 | 19.12 | Titanic | `titanic_tree_v1` | `titanic_tree_v1.csv` | `max_depth=10`; **10-fold** | те же | 0.8126 | **0.77272** | CV−LB ~0.04 — переобучение |
| 7 | 19.12 | Titanic | `titanic_tree_v2` | `titanic_tree_v2.csv` | depth=5, `min_samples_leaf=5`; **10-fold** | те же | 0.8047 | **0.77751** | якорь дерева §2.3–2.5; лучший LB тогда |
| 10 | 20.12 | Titanic | `titanic_tree_v3_no_fare` | `titanic_tree_v3_no_fare.csv` | §2.3: без **Fare** | без Fare | 0.7946 | **0.77272** | Fare оставляем |
| 11 | 20.12 | Titanic | `titanic_tree_v3_no_pclass` | `titanic_tree_v3_no_pclass.csv` | §2.3: без **Pclass** | без Pclass | 0.7957 | **0.73923** | Pclass критичен на LB |
| 12 | 20.12 | Titanic | `titanic_tree_v3_cat_ordinal` | `titanic_tree_v3_cat_ordinal.csv` | §2.4: ordinal vs OHE | те же | 0.8047 | **0.77751** | LB = v2; encoding не меняем → **ohe** |
| 15 | 20.12 | Titanic | `titanic_tree_v4_fare_log1p` | `titanic_tree_v4_fare_log1p.csv` | §2.5 разово: log1p на Fare | те же | **0.8047** | **0.77751** | LB = tree v2; в `main` сырой Fare |
| 16 | 20.12 | Titanic | `titanic_tree_v4_fare_clip_p99` | `titanic_tree_v4_fare_clip_p99.csv` | §2.5 разово: clip Fare p99 | те же | **0.8047** | **0.77751** | LB = tree v2; не клипаем в проде |
| 17 | 20.12 | Titanic | `titanic_tree_v4_fare_robust` | `titanic_tree_v4_fare_robust.csv` | §2.5: **RobustScaler** только на Fare | те же | **0.8047** | **0.77751** | LB = tree v2; без своего класса |

### Ансамбли — bagging / RF (`MODEL=rf`)

| # | дата | сорев | experiment | файл сабмита | гипотеза / что изменил | фичи | CV | LB | комментарий |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 9 | 19.12 | Titanic | `titanic_rf_v1` | `titanic_rf_v1.csv` | 100 est., depth=5, leaf=5, `max_features=sqrt` | те же | **0.8226** | **0.77751** | CV↑, LB = tree v2 |
| 22 | 21.12 | Titanic | `titanic_rf_v2` | `titanic_rf_v2.csv` | §4.5: 300 est., **depth=None**, leaf=2, `max_features=log2` | те же | **0.8305** | **0.77272** | CV↑, LB↓ vs rf v1 |

### Бустинги (sklearn GBM / CatBoost)

| # | дата | сорев | experiment | файл сабмита | гипотеза / что изменил | фичи | CV | LB | комментарий |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 23 | 22.12 | Titanic | `titanic_gbm_v1` | `titanic_gbm_v1.csv` | sklearn GBM: lr=0.1, depth=3, leaf=5, max_features=None, до 300 est., early stop `n_iter_no_change=10` | те же | **0.8249** | **0.77751** | CV↑ vs tree; LB = tree v2 / rf v1; черновик depth=None CV 0.8092 удалён |
| 24 | 22.12 | Titanic | `titanic_catboost_v1` | `titanic_catboost_v1.csv` | CatBoost: iterations=300, lr=0.1, depth=4; те же фичи + OHE | те же | **0.8316** | **0.77272** | CV↑ vs gbm v1 / rf v2; LB как rf v2 (ниже якоря 0.77751) |
| 25 | 22.12 | Titanic | `titanic_catboost_v2` | `titanic_catboost_v2.csv` | CatBoost слабее v1: depth=3, lr=0.05, max 500 iter, ES 30 на внутреннем 20% val; сабмит — refit full train, **38** деревьев | те же | **0.8181** | **0.78229** | CV↓ vs v1, LB↑ vs v1 и vs якорь 0.77751; слабая модель + ES сработали на Kaggle |
| 26 | 22.12 | Titanic | `titanic_catboost_v3` | `titanic_catboost_v3.csv` | те же гиперы что v2; простой `pipeline.fit` + `eval_fraction=0.2`, без refit на всём train; сабмит **65** деревьев | те же | **0.8182** | ⭐ **0.78468** | CV ≈ v2; CSV ≠ v2 на **35 / 418**; LB выше v2 на ~1 пассажира |

### LightGBM (`MODEL=lgbm`)

| # | дата | сорев | experiment | файл сабмита | гипотеза / что изменил | фичи | CV | LB | комментарий |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 27 | 24.12 | Titanic | `titanic_lgbm_v3` | `titanic_lgbm_v3.csv` | depth=3, leaves=7, lr=0.05, max 500 est., ES 30; `split_inner_val` + `fit_lgbm_with_early_stop` | те же | **0.8148** (10-fold) | **0.77272** | LB 28.12; как catboost v1 / rf v2; CV→LB ~−0.04 |

### XGBoost (`MODEL=xgb`)

| # | дата | сорев | experiment | файл сабмита | гипотеза / что изменил | фичи | CV | LB | комментарий |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 28 | 24.12 | Titanic | `titanic_xgb_v1` | `titanic_xgb_v1.csv` | depth=3, lr=0.05, max 500 est.; `split_inner_val` + `fit_xgb_with_early_stop`, ES 30 в конструкторе | те же | **0.8170** (10-fold) | **0.77751** | LB 28.12; = tree v2 / gbm v1; CV→LB ~−0.04; лучший LB среди lgbm/xgb/cb v1–v2 |

### Нейросеть (DNN / MLP)

| # | дата | сорев | experiment | файл сабмита | гипотеза / что изменил | фичи | CV | LB | комментарий |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 29 | 28.12 | Titanic | `titanic_mlp_v1` | `titanic_mlp_v1.csv` | v1: 1×hidden **64**, lr=1e-3, **50** эпох без ES; 10-fold CV на внешнем val; §9 full train → test | те же (§5 preprocess) | **0.7878** ± 0.0311 (10-fold) | **0.73684** | LB 28.12; CV→LB **~−0.05** (сильнее, чем у бустингов ~−0.04); ниже якоря tree/xgb **0.77751** — ожидаемо для первого MLP без ES/dropout |
| 30 | 29.12 | Titanic | `titanic_mlp_v2` | `titanic_mlp_v1.csv` | v2: inner val 20%, **ES** patience=5, `min_delta=1e-4`; §8.3 10-fold CV + §9.2 full train (fit/es) → test | те же | **0.7620** ± 0.0484 (10-fold, §8.3) | **0.74401** | LB 29.12; **+0.007** vs #29, всё ещё ниже tree/xgb **0.77751**; на Kaggle тот же filename, что #29 (`DNN_EXPERIMENT_TAG` был v1) — перезапись сабмита и локального CSV |
| 31 | 29.12 | Titanic | `titanic_mlp_v3` | `titanic_mlp_v3.csv` | v3: dropout **0.2**, wd **1e-4**, ES patience=5, **StepLR** step=15 γ=0.5; §8.4 CV + §9.3 full train | те же | **0.7238** ± 0.0373 (10-fold, §8.4) | **0.69138** | LB 29.12; **−0.053** vs #30 при CV уже ниже v2 — на ~900 строках dropout+wd+scheduler, вероятно, **перерегуляризация**; лучший MLP по LB пока **v2** (#30) |

---

**Метрика Titanic:** accuracy на train. **Hold-out** — один stratified split (`HOLDOUT_TEST_SIZE`). **CV** — StratifiedKFold (`N_FOLDS≥2`, `SEED=42`). **LB** — только после сабмита; схема валидации на LB не влияет.

---

## Заметки (свободно)

Короткие мысли, ссылки на ноутбуки Kaggle, что **не** сработало — без структуры.

- **EDA:**  
- **Препроцессинг (чеклист §2.2):** **StandardScaler** только в `make_numeric_transformer` при `MODEL=knn` (после imputer: Fare/Age в одном масштабе для расстояний). У **logreg/dummy** — только `SimpleImputer` на num, без scaler; **OHE** на категориях для всех. Отдельный сабмит «до/после scaler» не делали — сравнение по смыслу: knn v1/v2 vs logreg.  
- **Валидация (чеклист §3):** `logreg v2`: hold-out **0.7709** vs **10-fold** CV **0.7856** (`SEED=42`, `test_size=0.2`). У v1 та же картина (**0.7709** / **0.7857**) — сравнивали разными прогонами. Hold-out чуть ниже среднего CV. В config только **`cv`** или **`holdout`** за run. Submission каждый раз на full train; LB от режима не зависит.  
- **KNN гиперы (чеклист §4.3):** k=5/15; uniform (v1/v2) vs **distance** (v3). Лучший KNN: **v2 uniform** LB 0.76076; distance сильно просел на LB при том же CV.  
- **Категории (чеклист §2.4):** tree ordinal CV **0.8047**, LB **0.77751** (= tree v2 OHE). Logreg OHE/ordinal: CV **0.7856**, LB **0.75358** оба — на Kaggle прироста от смены encoding нет; в config **ohe**.
- **Fare / выбросы (чеклист §2.5):** EDA — хвост реальный, сырой Fare в **`main` (tree v2)**. **Logreg:** QT CV **0.7890**, Robust/сырой **0.7856**; на LB QT и Robust **0.75358** (= v2); лучший logreg на LB — clip **0.75837** (#19). **Tree:** transform Fare не меняет LB **0.77751** (#15–#17). Сабмиты в `submissions/`.
- **Код QT/Robust только на Fare** убран из `main`/`preprocessing` (LB не дал прироста). Вернуть при необходимости: [commit `f252e0b`](https://github.com/ivanvaluchevalex1996/final_project/commit/f252e0b) (`git checkout f252e0b -- config.py preprocessing.py main.py` или cherry-pick).
- **Корреляция / константы (чеклист §2.3):** константных нет. Без Fare: CV **0.7946**, LB **0.77272**. Без Pclass: CV **0.7957**, LB **0.73923** — **Pclass** на LB бьёт сильнее; обе фичи оставляем.
- **RF (чеклист §4.5):** **v1** #9 — 100 est., depth=5, leaf=5, sqrt → CV **0.8226**, LB **0.77751**. **v2** #22 — глубже/больше деревьев → CV **0.8305**, LB **0.77272** (хуже v1): на holdout test «раздувание» CV не переносится. Для сабмита лучше **rf v1**-стиль (как tree v2). Гиперы v1 — комментарий в `config.py`.
- **Sklearn GBM (#23):** lr=0.1, depth=3, leaf=5 → CV **0.8249**, LB **0.77751** (= tree v2 / rf v1). Учебный бустинг.
- **CatBoost (#24):** v1 iterations=300, lr=0.1, depth=4, OHE → CV **0.8316**, LB **0.77272**. CV лучше gbm/rf, LB как rf v2 — снова CV не переносится на Kaggle.
- **CatBoost (#25):** v2 depth=3, lr=0.05, ES → CV **0.8181**, сабмит **38** деревьев, LB **0.78229**. CV ниже v1, LB выше: для Titanic слабее + early stop важнее, чем максимум CV. CV v2 не сравнивать в лоб с v1: на фолде модель учится на 80% (остальное — val для early stop).
- **CatBoost (#26):** v3 — те же гиперы, простой fit + `eval_fraction`, без refit full train → CV **0.8182**, сабмит **65** деревьев, LB ⭐ **0.78468**. CV ≈ v2, CSV ≠ v2 на 35 пассажиров; на LB упрощённый протокол чуть лучше. Новый якорь сабмита.
- **LightGBM (#27):** v3 — CV **0.8148**; LB **0.77272** (28.12); ниже xgb v1 и якоря; CV не переносится на Kaggle сильнее, чем у xgb.
- **XGBoost (#28):** v1 — CV **0.8170**; LB **0.77751** (28.12) = tree v2; на LB лучший из пары lgbm/xgb, но ниже ⭐ catboost v3 **0.78468**.
- **Бустинги (CV 24.12, LB 28.12):** CV: gbm **0.8249** · cb v1 **0.8316** · cb v3 **0.8182** · xgb **0.8170** · lgbm **0.8148**. LB ⭐ **0.78468** (cb v3) · xgb **0.77751** · lgbm **0.77272**.
- **CatBoost, нативные категории (гипотеза, ещё не тестировали):** сейчас Pipeline делает imputer + OHE, CatBoost видит только числа и `cat_features` не передаём. Документация CatBoost: OHE на препроцессинге не делать, категории отдать модели. Проверить отдельно: сырые `Sex` / `Embarked` (строки, пропуски → `"missing"`), `cat_features`, без OHE; те же гиперы что v3; сравнить CV и LB с якорем **0.78468**. `Alone` и выбор колонок оставить. Imputer для CatBoost не обязателен (сам обрабатывает NaN в числах).
- **Идеи на потом:** опц. KNN `metric=manhattan` — не обязательно; CatBoost без OHE, нативные `Sex`/`Embarked`.
## EDA → выводы для пайплайна (черновик)

Сюда можно копировать из `EDA.ipynb`, когда готов список. Потом перенесёшь в код/config.

1.
2.
3.