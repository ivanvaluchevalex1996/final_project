# Журнал — final_project (Titanic → House Prices)

Отдельно от кода. Сюда: что пробовал, какой скор, вывод.  
Из [Порядок работы.md](./Порядок%20работы.md): гипотеза → **CV** → **LB** (лидерборд Kaggle).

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
- [x] Hold-out vs 5-fold CV (logreg, `VALIDATION_MODE=both`) — чеклист §3
- [x] Сравнение CV: logreg 5-fold vs 10-fold
- [ ] …дальше по [чеклисту](./Final%20Project%20Checklist%20—%20Notion.md)
- [x] **§2.5:** выбросы Fare в EDA; QT/Robust на logreg — LB **0.75358** (= v2); в `main` сырой Fare. Код эксперимента: [commit `f252e0b`](https://github.com/ivanvaluchevalex1996/final_project/commit/f252e0b).

**Фокус на этой неделе (одна строка):**  
_CatBoost / LGBM / XGB (§4.6); якорь LB ⭐ **0.77751** — tree v2, rf v1, **gbm v1**_

---

## Таблица Solution

Одна строка = один осмысленный run. Новые строки добавляй **в блок своей модели** (`MODEL` в config).

**experiment** = `{COMPETITION}_{MODEL}_{EXPERIMENT_TAG}`. **#** в таблице — сквозной номер run (для ссылок); при добавлении увеличивай.

**Сводка LB (Titanic):** ⭐ **0.77751** — `tree_v2` (основной сабмит), `rf_v1`, `gbm_v1`, `tree_v3_cat_ordinal` (LB тот же); logreg **0.75358**; лучший KNN **0.76076** (v2).

**⭐** в колонке LB — лучший public score на соревновании на данный момент.

### Бейзлайн (`MODEL=dummy`)

| # | дата | сорев | experiment | файл сабмита | гипотеза / что изменил | фичи | CV | LB | комментарий |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 18.12 | Titanic | `titanic_dummy_v1` | `titanic_baseline_v1.csv` | DummyClassifier most_frequent | Pclass, Fare, Age, Alone, Sex, Embarked | 0.6162 | **0.62200** | нижняя планка; CV ≈ LB |

### Логистическая регрессия (`MODEL=logreg`)

| # | дата | сорев | experiment | файл сабмита | гипотеза / что изменил | фичи | CV | LB | комментарий |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 18.12 | Titanic | `titanic_logreg_v1` | `titanic_baseline_v1.csv` | imputer+OHE, Alone; `both`: holdout + **5-fold** | те же | holdout **0.7709**, CV **0.7857** (5-fold) | **0.75358** | первый logreg; LB ≈ CV −0.03 |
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
| 7 | 19.12 | Titanic | `titanic_tree_v2` | `titanic_tree_v2.csv` | depth=5, `min_samples_leaf=5`; **10-fold** | те же | 0.8047 | ⭐ **0.77751** | основной лучший сабмит; якорь §2.3–2.5 |
| 10 | 20.12 | Titanic | `titanic_tree_v3_no_fare` | `titanic_tree_v3_no_fare.csv` | §2.3: без **Fare** | без Fare | 0.7946 | **0.77272** | Fare оставляем |
| 11 | 20.12 | Titanic | `titanic_tree_v3_no_pclass` | `titanic_tree_v3_no_pclass.csv` | §2.3: без **Pclass** | без Pclass | 0.7957 | **0.73923** | Pclass критичен на LB |
| 12 | 20.12 | Titanic | `titanic_tree_v3_cat_ordinal` | `titanic_tree_v3_cat_ordinal.csv` | §2.4: ordinal vs OHE | те же | 0.8047 | ⭐ **0.77751** | LB = v2; encoding не меняем → **ohe** |
| 15 | 20.12 | Titanic | `titanic_tree_v4_fare_log1p` | `titanic_tree_v4_fare_log1p.csv` | §2.5 разово: log1p на Fare | те же | **0.8047** | ⭐ **0.77751** | LB = tree v2; в `main` сырой Fare |
| 16 | 20.12 | Titanic | `titanic_tree_v4_fare_clip_p99` | `titanic_tree_v4_fare_clip_p99.csv` | §2.5 разово: clip Fare p99 | те же | **0.8047** | ⭐ **0.77751** | LB = tree v2; не клипаем в проде |
| 17 | 20.12 | Titanic | `titanic_tree_v4_fare_robust` | `titanic_tree_v4_fare_robust.csv` | §2.5: **RobustScaler** только на Fare | те же | **0.8047** | ⭐ **0.77751** | LB = tree v2; без своего класса |

### Ансамбли — bagging / RF (`MODEL=rf`)

| # | дата | сорев | experiment | файл сабмита | гипотеза / что изменил | фичи | CV | LB | комментарий |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 9 | 19.12 | Titanic | `titanic_rf_v1` | `titanic_rf_v1.csv` | 100 est., depth=5, leaf=5, `max_features=sqrt` | те же | **0.8226** | ⭐ **0.77751** | CV↑, LB = tree v2 |
| 22 | 21.12 | Titanic | `titanic_rf_v2` | `titanic_rf_v2.csv` | §4.5: 300 est., **depth=None**, leaf=2, `max_features=log2` | те же | **0.8305** | **0.77272** | CV↑, LB↓ vs rf v1 |

### Бустинги (sklearn GBM / CatBoost / LightGBM / XGBoost)

| # | дата | сорев | experiment | файл сабмита | гипотеза / что изменил | фичи | CV | LB | комментарий |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 23 | 22.12 | Titanic | `titanic_gbm_v1` | `titanic_gbm_v1.csv` | sklearn GBM: lr=0.1, depth=3, leaf=5, max_features=None, до 300 est., early stop `n_iter_no_change=10` | те же | **0.8249** | ⭐ **0.77751** | CV↑ vs tree; LB = tree v2 / rf v1; черновик depth=None CV 0.8092 удалён; §4.6 ещё CatBoost/LGBM/XGB |

### Нейросеть (DNN / MLP) — пока пусто

_Добавь таблицу после первого run._

---

**Метрика Titanic:** accuracy на train. **Hold-out** — один stratified split (`HOLDOUT_TEST_SIZE`). **CV** — StratifiedKFold (`N_FOLDS≥2`, `SEED=42`). **LB** — только после сабмита; схема валидации на LB не влияет.

---

## Заметки (свободно)

Короткие мысли, ссылки на ноутбуки Kaggle, что **не** сработало — без структуры.

- **EDA:**  
- **Препроцессинг (чеклист §2.2):** **StandardScaler** только в `make_numeric_transformer` при `MODEL=knn` (после imputer: Fare/Age в одном масштабе для расстояний). У **logreg/dummy** — только `SimpleImputer` на num, без scaler; **OHE** на категориях для всех. Отдельный сабмит «до/после scaler» не делали — сравнение по смыслу: knn v1/v2 vs logreg.  
- **Валидация (чеклист §3):** `logreg v2`: hold-out **0.7709** vs **10-fold** CV **0.7856** (`SEED=42`, `test_size=0.2`). Раньше `logreg v1` + `both`: holdout **0.7709**, **5-fold** **0.7857** — картина та же. Hold-out чуть ниже среднего CV; одним split можно недооценить/переоценить. **CV / holdout** — только консоль и журнал; **submission** пишется каждый run на full train. LB от `VALIDATION_MODE` не зависит.  
- **KNN гиперы (чеклист §4.3):** k=5/15; uniform (v1/v2) vs **distance** (v3). Лучший KNN: **v2 uniform** LB 0.76076; distance сильно просел на LB при том же CV.  
- **Категории (чеклист §2.4):** tree ordinal CV **0.8047**, LB **0.77751** (= tree v2 OHE). Logreg OHE/ordinal: CV **0.7856**, LB **0.75358** оба — на Kaggle прироста от смены encoding нет; в config **ohe**.
- **Fare / выбросы (чеклист §2.5):** EDA — хвост реальный, сырой Fare в **`main` (tree v2)**. **Logreg:** QT CV **0.7890**, Robust/сырой **0.7856**; на LB QT и Robust **0.75358** (= v2); лучший logreg на LB — clip **0.75837** (#19). **Tree:** transform Fare не меняет LB ⭐ **0.77751** (#15–#17). Сабмиты в `submissions/`.
- **Код QT/Robust только на Fare** убран из `main`/`preprocessing` (LB не дал прироста). Вернуть при необходимости: [commit `f252e0b`](https://github.com/ivanvaluchevalex1996/final_project/commit/f252e0b) (`git checkout f252e0b -- config.py preprocessing.py main.py` или cherry-pick).
- **Корреляция / константы (чеклист §2.3):** константных нет. Без Fare: CV **0.7946**, LB **0.77272**. Без Pclass: CV **0.7957**, LB **0.73923** — **Pclass** на LB бьёт сильнее; обе фичи оставляем.
- **RF (чеклист §4.5):** **v1** #9 — 100 est., depth=5, leaf=5, sqrt → CV **0.8226**, LB ⭐ **0.77751**. **v2** #22 — глубже/больше деревьев → CV **0.8305**, LB **0.77272** (хуже v1): на holdout test «раздувание» CV не переносится. Для сабмита лучше **rf v1**-стиль (как tree v2). Гиперы v1 — комментарий в `config.py`.
- **Sklearn GBM (#23):** lr=0.1, depth=3, leaf=5 → CV **0.8249**, LB ⭐ **0.77751** (= tree v2 / rf v1). Учебный бустинг; чеклист §4.6 всё ещё CatBoost / LGBM / XGB.
- **Идеи на потом:** опц. KNN `metric=manhattan` — не обязательно.
## EDA → выводы для пайплайна (черновик)

Сюда можно копировать из `EDA.ipynb`, когда готов список. Потом перенесёшь в код/config.

1.
2.
3.