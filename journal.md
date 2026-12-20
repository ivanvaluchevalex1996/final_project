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

**Фокус на этой неделе (одна строка):**  
_опц. RF v2 (другие гиперы) / фичи / бустинг; tree `ccp_alpha` — не обязательно_

---

## Таблица Solution

Добавляй **новую строку сверху** или снизу — как удобнее; главное — одна строка = один осмысленный run.

Колонка **experiment** = `{COMPETITION}_{MODEL}_{EXPERIMENT_TAG}` из `config` (`EXPERIMENT_TAG`: v1, v2…). **Версию меняешь**, когда новый смысловой эксперимент (фичи, `N_FOLDS`, k…), не когда только переключил `holdout` ↔ `cv`. Один **v1** может быть одна строка в таблице; отдельная строка на каждый режим валидации не нужна.

| #   | дата  | сорев   | experiment          | файл сабмита              | гипотеза / что изменил                                                                    | фичи                                    | CV                                          | LB          | комментарий                                                                                           |
| --- | ----- | ------- | ------------------- | ------------------------- | ----------------------------------------------------------------------------------------- | --------------------------------------- | ------------------------------------------- | ----------- | ----------------------------------------------------------------------------------------------------- |
| 1   | 18.12 | Titanic | `titanic_dummy_v1`  | `titanic_baseline_v1.csv` | DummyClassifier most_frequent                                                             | Pclass, Fare, Age, Alone, Sex, Embarked | 0.6162                                      | **0.62200** | нижняя планка; CV ≈ LB                                                                                |
| 2   | 18.12 | Titanic | `titanic_logreg_v1` | `titanic_baseline_v1.csv` | Pipeline imputer+OHE, Alone; сабмит + локально `both`: holdout + **5-fold**               | те же                                   | holdout **0.7709**, CV **0.7857** (5-fold)  | **0.75358** | **v1** = первый logreg; LB ≈ CV −0.03                                                                 |
| 3   | 18.12 | Titanic | `titanic_knn_v1`    | `titanic_knn_v1.csv`      | KNN+scaler; `k=5`, uniform, minkowski; **5-fold**                                         | те же                                   | 0.8002                                      | **0.75598** | CV выше, чем у v2 при 10-fold — сравнивать осторожно (разное K fold)                                  |
| 4   | 18.12 | Titanic | `titanic_logreg_v2` | `titanic_logreg_v2.csv`   | logreg; **10-fold CV** и отдельно **holdout 20%** (разные `VALIDATION_MODE`, один config) | те же                                   | holdout **0.7709**, CV **0.7856** (10-fold) | **0.75358** | сабмит один: full train → test; при переключении cv/holdout файл **перезаписывается**, LB не меняется |
| 5   | 18.12 | Titanic | `titanic_knn_v2`    | `titanic_knn_v2.csv`      | `k=15`, uniform, minkowski; **10-fold**                                                   | те же                                   | 0.7968                                      | **0.76076** | +0.005 vs knn v1 на LB                                                                                |
| 6   | 19.12 | Titanic | `titanic_tree_v1`   | `titanic_tree_v1.csv`     | DecisionTree, `max_depth=10`; imputer+OHE; **10-fold**                                    | те же                                   | 0.8126                                      | **0.77272** | CV−LB ~0.04 — переобучение                                                                            |
| 7   | 19.12 | Titanic | `titanic_tree_v2`   | `titanic_tree_v2.csv`     | `max_depth=5`, `min_samples_leaf=5`; **10-fold**                                          | те же                                   | 0.8047                                      | **0.77751** | **лучший LB**; +0.005 vs tree v1; CV↓ но LB↑ — регуляризация сработала                                  |
| 8   | 19.12 | Titanic | `titanic_knn_v3`    | `titanic_knn_v3.csv`      | `k=15`, **`weights=distance`**, minkowski; **10-fold** (vs v2 uniform)                    | те же                                   | 0.7968                                      | **0.72727** | CV как v2, LB −0.033 — distance для сабмита не берём; чеклист §4.3 закрыт                                  |
| 9   | 19.12 | Titanic | `titanic_rf_v1`     | `titanic_rf_v1.csv`       | RF `n_estimators=100`, `max_depth=5`, `min_samples_leaf=5`, `max_features=sqrt`; **10-fold** (как tree v2) | те же                                   | **0.8226**                                  | **0.77751** | LB **= tree v2**; CV↑ (~+0.018), CV−LB ~0.045 — ансамбль стабилизировал CV, на test без прироста; см. заметку RF |
| 10  | 20.12 | Titanic | `titanic_tree_v3_no_fare` | `titanic_tree_v3_no_fare.csv` | §2.3: `DROP_FEATURES=['Fare']`, tree depth=5 leaf=5; **10-fold** | без Fare | **0.7946** | — | база tree v2 **0.8047**; −0.010 CV → **Fare оставляем** |
| 11  | 20.12 | Titanic | `titanic_tree_v3_no_pclass` | `titanic_tree_v3_no_pclass.csv` | §2.3: `DROP_FEATURES=['Pclass']`, те же гиперы | без Pclass | **0.7957** | — | тоже хуже v2 → **Pclass оставляем**; пара коррелирует, но обе полезны на CV |

**Метрика Titanic:** accuracy на train. **Hold-out** — один stratified split (`HOLDOUT_TEST_SIZE`). **CV** — StratifiedKFold (`N_FOLDS≥2`, `SEED=42`). **LB** — только после сабмита; схема валидации на LB не влияет.

---

## Заметки (свободно)

Короткие мысли, ссылки на ноутбуки Kaggle, что **не** сработало — без структуры.

- **EDA:**  
- **Препроцессинг (чеклист §2.2):** **StandardScaler** только в `make_numeric_transformer` при `MODEL=knn` (после imputer: Fare/Age в одном масштабе для расстояний). У **logreg/dummy** — только `SimpleImputer` на num, без scaler; **OHE** на категориях для всех. Отдельный сабмит «до/после scaler» не делали — сравнение по смыслу: knn v1/v2 vs logreg.  
- **Валидация (чеклист §3):** `logreg v2`: hold-out **0.7709** vs **10-fold** CV **0.7856** (`SEED=42`, `test_size=0.2`). Раньше `logreg v1` + `both`: holdout **0.7709**, **5-fold** **0.7857** — картина та же. Hold-out чуть ниже среднего CV; одним split можно недооценить/переоценить. **CV / holdout** — только консоль и журнал; **submission** пишется каждый run на full train. LB от `VALIDATION_MODE` не зависит.  
- **KNN гиперы (чеклист §4.3):** k=5/15; uniform (v1/v2) vs **distance** (v3). Лучший KNN: **v2 uniform** LB 0.76076; distance сильно просел на LB при том же CV.  
- **Корреляция / константы (чеклист §2.3):** среди входов модели константных нет. Без **Fare** CV **0.7946**, без **Pclass** **0.7957** vs tree v2 **0.8047** — обе фичи оставляем; дублирование Pclass↔Fare на CV не мешает.
- **RF v1 (чеклист §4.5):** те же `depth=5`, `min_samples_leaf=5`, что tree v2 + 100 деревьев. CV **0.8226**, LB **0.77751** (= tree v2). Больше деревьей ≠ лучше LB: базовые деревья **мелкие и похожие**, усреднение мало меняет **ошибки на test**; потолок ~0.78 — фичи/шум. **rf v2:** `max_depth=None` или больше `n_estimators` — проверить, даст ли LB > 0.77751.
- **Идеи на потом:** опц. KNN `metric=manhattan` — не обязательно.

---

## EDA → выводы для пайплайна (черновик)

Сюда можно копировать из `EDA.ipynb`, когда готов список. Потом перенесёшь в код/config.

1.
2.
3.