# Se4enov — ИИ-классификация записей из продуктовых чеков для оценки рациона питания

Проект стажировки для **Сеченовского университета** (Непрерывное медицинское образование): *«Создание ИИ-системы классификации записей из продуктовых чеков для дальнейшей оценки рациона питания»*. 

Лендинг: https://ai-hunter.ru/sechenovskiy

**Задача:** классифицировать записи из чеков (приложение «Проверка чеков ФНС») по категориям продуктов, чтобы автоматизировать анализ химического состава купленных продуктов и дальнейшую оценку рациона.

- **На входе:** записи из чеков, вручную размеченные студентами Сеченовского университета, и таблица химического состава продуктов по российскому справочнику.
- **На выходе:** категория продукта для каждой строки чека, по которой можно посчитать нутриенты покупки; в проекте — Telegram-боты и настольные интерфейсы, выдающие таблицу в формате заказчика.
- **Результат проекта (по лендингу):** лучшая точность на сильно несбалансированных данных заказчика — 90,8%.

## Моя роль в проекте

- **ML и анализ данных:** предобработка и визуализация данных, TF-IDF, обучение и сравнение классификаторов (MLP, Logistic Regression, SVM, Naive Bayes) — pandas, scikit-learn, matplotlib, Plotly, seaborn.
- **Telegram-бот:** разработала бота fine_diet_bot и встроила в него обученную модель — telebot, aiogram, pickle.
- **Разработка и автоматизация:** ведение проекта на GitHub, автоматизация анализа и тестирования моделей, OpenAI API.

Продолжение проекта — Telegram-бот **[FineDiet](https://github.com/BizziBerry/finediet-bot)**: из чека получает, что вы едите, чего не хватает, куда уходят деньги, и составляет план покупок на неделю.

## Данные на Kaggle

| Датасет | Что внутри |
|---|---|
| [Russian Receipts: Food Classification Dataset](https://www.kaggle.com/datasets/bizziberri/purchase-data) | 82 216 строк из российских продуктовых чеков, размеченных по 1 053 категориям продуктов; разобранные вес и единицы измерения |
| [Russian Grocery Categories to USDA Nutrients](https://www.kaggle.com/datasets/bizziberri/russian-grocery-categories-to-usda-nutrients) | 771 категория, сопоставленная с записями USDA FoodData Central (CC0): 24 нутриента на 100 г, флаг американского обогащения; плюс данные бенчмарка |

Нутриентов из российского справочника (книга защищена авторским правом) в репозитории и датасетах нет — вместо них открытые значения USDA.

## 1. Классификация строк чека

Ноутбук: [Russian Receipts: Food Classification Baselines](https://www.kaggle.com/code/bizziberri/russian-receipts-food-classification-baselines) — `notebooks/russian-receipts-food-classification-baselines.ipynb`.

Названия из чеков короткие и «грязные»: сокращения (`креветки королевск.`), слитные единицы (`1кг`), опечатки, бренды. Треть строк — непродовольственные товары, а у многих категорий всего несколько примеров. Отложенная выборка 20%, стратифицированно:

| Модель | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| Naive Bayes, TF-IDF слов | 0.637 | 0.112 | 0.550 |
| Logistic Regression, TF-IDF слов | 0.798 | 0.337 | 0.760 |
| MLP (100 нейронов), TF-IDF слов | 0.853 | 0.561 | 0.843 |
| Linear SVM, TF-IDF слов | 0.862 | 0.537 | 0.846 |
| **Linear SVM, слова + символьные n-граммы** | **0.912** | **0.688** | **0.903** |

- **Символьные n-граммы** (2–5 символов) лучше всего справляются с сокращениями и опечатками: +5 п. п. accuracy и +0.15 macro F1 к Linear SVM на словах.
- **Macro F1 заметно ниже accuracy**: почти весь разрыв — из-за редких категорий. У категорий с 1–5 обучающими примерами F1 ≈ 0.39, у категорий с >1000 примеров — 0.96.

## 2. От чека к нутриентам

Ноутбук: [Russian grocery → USDA nutrients: quick start](https://www.kaggle.com/code/bizziberri/russian-grocery-usda-nutrients-quick-start) — `notebooks/russian-grocery-usda-nutrients-quick-start.ipynb`.

Как пользоваться таблицей нутриентов: продукты с наибольшей плотностью белка, источники витамина D и кальция (доля нормы по МР 2.3.1.0253-21), почему важен флаг американского обогащения (медианы у обогащённых зерновых: железо в 2,5 раза, тиамин в 2 раза, фолаты в 6,6 раза выше). Соединение с размеченными чеками даёт нутриенты для **83%** продовольственных строк.

## 3. Бенчмарк: могут ли LLM работать в приложении питания

[Russian grocery & nutrition (pilot)](https://www.kaggle.com/benchmarks/bizziberri/russian-grocery-and-nutrition-pilot) — бенчмарк на Kaggle из трёх задач, построенный на этих данных:

| Задача | Что проверяет |
|---|---|
| [Russian grocery names → USDA records](https://www.kaggle.com/benchmarks/tasks/bizziberri/russian-grocery-usda-match) | 168 названий: выбрать подходящую запись USDA из пяти, ответить «нет подходящей» (NONE) или «нужно уточнить» (ASK) |
| [Nutrients per portion](https://www.kaggle.com/benchmarks/tasks/bizziberri/russian-grocery-portion-math) | 120 вопросов: пересчитать нутриенты со 100 г на порцию («0,4 кг», «3 шт. по 55 г»), с ловушками ккал → кДж и мг → г |
| [English names → USDA records](https://www.kaggle.com/benchmarks/tasks/bizziberri/english-grocery-usda-match) | те же 168 продуктов с названиями на английском — насколько трудность связана с языком |

| Модель | Названия RU* | Порции | Названия EN |
|---|---|---|---|
| Gemini 3.8 Flash | 0.92 | 1.00 | 0.92 |
| Claude Sonnet 5.5 | 0.90 | 0.99 | 0.89 |
| Claude Haiku 5.5 | 0.885 | 0.96 | 0.83 |
| Gemini 3.5 Flash-Lite | 0.865 | 0.92 | 0.85 |
| GPT-5.4 mini | 0.86 | 0.85 | 0.85 |
| gpt-oss-120b | 0.84 | 0.81 | 0.84 |
| GPT-5.4 nano | 0.58 | 0.63 | 0.62 |

\* среднее двух прогонов.

- **Разрыв из-за языка небольшой:** у большинства моделей перевод названий на английский меняет балл в пределах шума (±0.02).
- **Пересчёт порций лучше разделяет модели**, и слабые ошибаются по-разному: одни возвращают правильно оформленное, но бессмысленное число, другие ошибаются в арифметике (не делят на 100, путают доли упаковки, ккал → кДж).
- Это пилот: NONE- и ASK-вопросов мало (13 и 19), различия меньше ±0.02 незначимы. В задаче «Порции» формулировки вида «половина упаковки 180 г» допускают второе прочтение — исправлено в данных для следующей версии.

Код задач и сборки данных — в папке `benchmark/`; данные — в датасете [Russian Grocery Categories to USDA Nutrients](https://www.kaggle.com/datasets/bizziberri/russian-grocery-categories-to-usda-nutrients).

## Структура

```
notebooks/russian-receipts-food-classification-baselines.ipynb   классификация строк чека: 5 моделей
notebooks/russian-grocery-usda-nutrients-quick-start.ipynb       таблица нутриентов USDA и соединение с чеками
benchmark/task1_russian_names_usda_match.py                      задача 1 бенчмарка (Kaggle Benchmarks)
benchmark/task2_nutrients_per_portion.py                         задача 2
benchmark/task3_english_names_usda_match.py                      задача 3
benchmark/build_items.py, finalize_items.py                      сборка вопросов задач 1 и 3 из USDA SR Legacy
benchmark/build_portion_items.py, names_en.py                    вопросы задачи 2, английские названия
```

## Источники и лицензии

- Значения нутриентов: USDA FoodData Central, SR Legacy (CC0).
- Категории продуктов следуют российскому справочнику химического состава (Тутельян, 2012); значения из справочника не публикуются.
- Код — MIT License. Задачи бенчмарка также опубликованы на Kaggle под Apache 2.0.

---

# English summary

Internship project for **Sechenov University** (Continuing Medical Education): an AI system that classifies grocery receipt lines (from the Russian Federal Tax Service receipt app) into food categories, so that purchases can be turned into nutrition data for diet assessment. 

Landing page: https://ai-hunter.ru/sechenovskiy. 

My role: data analysis and preprocessing, TF-IDF features, training and evaluating the classifiers (MLP, Logistic Regression, SVM, Naive Bayes), data visualisation, and the Telegram bot fine_diet_bot with the trained model integrated. 

The project continues as the Telegram bot [FineDiet](https://github.com/BizziBerry/finediet-bot).

- **Receipt line classification** ([notebook](https://www.kaggle.com/code/bizziberri/russian-receipts-food-classification-baselines), [dataset](https://www.kaggle.com/datasets/bizziberri/purchase-data)): 82k labelled lines, 1,053 categories. A linear SVM on word + character n-gram TF-IDF reaches **0.912 accuracy / 0.688 macro F1** on a 20% hold-out (best word-only baseline: 0.862 / 0.537); rare categories account for most of the macro-F1 gap.
- **From receipts to nutrients** ([notebook](https://www.kaggle.com/code/bizziberri/russian-grocery-usda-nutrients-quick-start), [dataset](https://www.kaggle.com/datasets/bizziberri/russian-grocery-categories-to-usda-nutrients)): 771 categories mapped to USDA FoodData Central (CC0), 24 nutrients per 100 g, with a flag for US fortification; 83% of food receipt lines get nutrients.
- **Benchmark** [Russian grocery & nutrition (pilot)](https://www.kaggle.com/benchmarks/bizziberri/russian-grocery-and-nutrition-pilot): three Kaggle Benchmarks tasks (Russian names → USDA, nutrients per portion, English names → USDA) run on seven LLMs. The language gap is small; portion arithmetic separates models best.

Nutrient values from the copyrighted Russian reference book are not included; open USDA values are used instead. Code: MIT License.
