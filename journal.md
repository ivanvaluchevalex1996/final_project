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
- [ ] KNN в `main` + scaler; CV и при желании LB
- [ ] Сравнение LB: 1 fold vs 5 folds (`N_FOLDS`)
- [ ] …дальше по [чеклисту](./Final%20Project%20Checklist%20—%20Notion.md)

**Фокус на этой неделе (одна строка):**  
_KNN + нормализация числовых фичей; зафиксировать CV/LB в таблице_

---

## Таблица Solution

Добавляй **новую строку сверху** или снизу — как удобнее; главное — одна строка = один осмысленный run.

| # | дата | сорев | гипотеза / что изменил | модель / фичи | CV (метрика) | LB | комментарий |
|---|------|-------|-------------------------|---------------|--------------|-----|-------------|
| 1 | 18.12 | Titanic | первый end-to-end: Pipeline (imputer + OHE), Alone, 5-fold CV, fit full train | logreg; Pclass, Fare, Age, Alone, Sex, Embarked | 0.7857 | **0.75358** | сабмит `titanic_baseline_v1.csv`; LB ≈ CV −0.03 — ок для baseline |
| 2 | 18.12 | Titanic | `MODEL=dummy`, тот же Pipeline и фичи | DummyClassifier `most_frequent`; Pclass, Fare, Age, Alone, Sex, Embarked | 0.6162 | **0.62200** | Kaggle submit `titanic_baseline_v1.csv` (то же имя файла, что у logreg); CV ≈ LB — модель почти константа |
| 3 | | | | | | | |

**Метрика Titanic:** accuracy (доля верных на CV).  
**CV** — StratifiedKFold на train (`N_FOLDS=5`, `SEED=42`). **LB** — public leaderboard Kaggle после сабмита.

---

## Заметки (свободно)

Короткие мысли, ссылки на ноутбуки Kaggle, что **не** сработало — без структуры.

- **EDA:**  
- **Препроцессинг:** dummy не использует фичи по сути (всегда мода) — препроцессинг для LB не важен; CV/LB совпали (~0.62).  
- **Идеи на потом:** `EXPERIMENT_NAME` в config считается из `COMPETITION` + `MODEL` + `EXPERIMENT_TAG` → отдельный csv на run (например `titanic_logreg_v1.csv`). Новая итерация той же модели — подними `EXPERIMENT_TAG` до `v2`.  

---

## EDA → выводы для пайплайна (черновик)

Сюда можно копировать из `EDA.ipynb`, когда готов список. Потом перенесёшь в код/config.

1.  
2.  
3.  