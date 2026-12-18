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
- [ ] KNN: ещё гиперы (`k`, `weights`) → `EXPERIMENT_TAG` v2…
- [ ] Сравнение LB: 1 fold vs 5 folds (`N_FOLDS`)
- [ ] …дальше по [чеклисту](./Final%20Project%20Checklist%20—%20Notion.md)

**Фокус на этой неделе (одна строка):**  
_подбор KNN-гиперов или дерево/RF; эксперимент 1 vs 5 folds_

---

## Таблица Solution

Добавляй **новую строку сверху** или снизу — как удобнее; главное — одна строка = один осмысленный run.

Колонка **experiment** = `{COMPETITION}_{MODEL}_{EXPERIMENT_TAG}` → локальный csv; **файл сабмита** — как заливал на Kaggle.

| # | дата | сорев | experiment | файл сабмита | гипотеза / что изменил | фичи | CV | LB | комментарий |
|---|------|-------|------------|--------------|-------------------------|------|-----|-----|-------------|
| 1 | 18.12 | Titanic | `titanic_dummy_v1` | `titanic_baseline_v1.csv` | DummyClassifier most_frequent | Pclass, Fare, Age, Alone, Sex, Embarked | 0.6162 | **0.62200** | нижняя планка; CV ≈ LB |
| 2 | 18.12 | Titanic | `titanic_logreg_v1` | `titanic_baseline_v1.csv` | Pipeline imputer+OHE, Alone, 5-fold | те же | 0.7857 | **0.75358** | LB ≈ CV −0.03 |
| 3 | 18.12 | Titanic | `titanic_knn_v1` | `titanic_knn_v1.csv` | KNN: imputer+**StandardScaler** на num; `k=5`, `weights=uniform`, `metric=minkowski` | те же | 0.8002 | **0.75598** | CV лучше logreg; LB +0.002 vs logreg; fold2 слабее (0.75) |
| 4 | | | | | | | | | |

**Метрика Titanic:** accuracy (доля верных на CV).  
**CV** — StratifiedKFold на train (`N_FOLDS=5`, `SEED=42`). **LB** — public leaderboard Kaggle после сабмита.

---

## Заметки (свободно)

Короткие мысли, ссылки на ноутбуки Kaggle, что **не** сработало — без структуры.

- **EDA:**  
- **Препроцессинг:** KNN — scaler только на num; категории OHE. Разрыв CV (0.80) vs LB (0.76) больше, чем у logreg — смотреть стабильность фолдов и гиперы.  
- **Идеи на потом:** `weights=distance`, другой `k`; дерево/RF по чеклисту.  

---

## EDA → выводы для пайплайна (черновик)

Сюда можно копировать из `EDA.ipynb`, когда готов список. Потом перенесёшь в код/config.

1.  
2.  
3.  