# %% [markdown]
# # Russian grocery: nutrients per portion (pilot)
# Given a USDA FoodData Central (SR Legacy) record and its nutrients per 100 g, can a model compute the amount in a
# portion described the way people describe it ("0,4 кг", "3 шт. по 55 г", "половина упаковки 200 г"),
# including unit changes (kcal -> kJ, mg -> g)? The reference answer is computed exactly from USDA values.
# Data: bizziberri/russian-grocery-categories-to-usda-nutrients (file bench_portion.csv).
# Score = share of ALL items answered within 2% of the reference; failed or lost calls count as wrong.

# %%
import glob
import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import kaggle_benchmarks as kbench

os.environ["RENDER_SUBRUNS"] = "False"
path = (sorted(glob.glob("/kaggle/input/**/bench_portion.csv", recursive=True)) or ["bench_portion.csv"])[0]
items = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
print(path, len(items), items.trap.replace("", "none").value_counts().to_dict())

PROMPT = """Ты помогаешь приложению для подсчёта питания. Покупка: «{name}».
Ей соответствует запись USDA FoodData Central: {record}.
Состав на 100 г: {per100}.

Сколько {nutrient} ({unit}) содержится в: {portion}?
Ответь одним числом в единицах «{unit}», без пояснений."""


@dataclass
class Number:
    value: float


NUM = re.compile(r"[-+]?(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[.,]\d+)?(?:[eE][-+]?\d+)?")


def _num(x):
    try:
        return float(re.sub(r"[ \u00a0\u202f]", "", x).replace(",", "."))
    except ValueError:
        return None


def parse_number(text):
    """Число из ответа модели. Модели иногда показывают расчёт («3 × 55 г = 165 г … **421**»), поэтому по порядку:
    1) последнее число, выделенное **жирным**; 2) число после последнего «=» или «≈»;
    3) единственное число в ответе; 4) ответ начинается с числа, а остальные числа только в скобках («0,008 (витамин B12)»).
    Иначе - ответ неоднозначный (None)."""
    t = str(text).strip()
    bold = re.findall(r"\*\*\s*[≈~]?\s*(" + NUM.pattern + r")", t)
    if bold:
        return _num(bold[-1])
    eq = re.split(r"[=≈]", t)
    if len(eq) > 1:
        tail = NUM.findall(eq[-1])
        if tail:
            return _num(tail[0])
    found = NUM.findall(t)
    if len(found) == 1:
        return _num(found[0])
    m = NUM.match(t.lstrip("≈~:; "))
    if m and not NUM.search(re.sub(r"\([^)]*\)", "", t[m.end() + (len(t) - len(t.lstrip("≈~:; "))):])):
        return _num(m.group(0))
    return None

def ask(llm, prompt, schema, attempts=3):
    """Ответ модели с повторами при технических сбоях. Возвращает (ответ_по_schema_или_текст, ошибка)."""
    last = None
    for _ in range(attempts):
        try:
            return llm.prompt(prompt, schema=schema), None
        except Exception as e:          # модель не умеет schema или временный сбой - пробуем текстом
            last = e
        try:
            return str(llm.prompt(prompt + "\nReply with the answer only.")), None
        except Exception as e:
            last = e
    return None, repr(last)[:200]


# %%
@kbench.task(store_task=False)
def portion_item(llm, item_id, name, record, fdc_id, per100, nutrient, unit, portion, grams, answer, trap) -> dict:
    prompt = PROMPT.format(name=name, record=record, per100=per100, nutrient=nutrient, unit=unit, portion=portion)
    resp, err = ask(llm, prompt, Number)
    if resp is None:
        value = None
    elif isinstance(resp, str):
        value = parse_number(resp)
    else:
        try:
            value = float(resp.value)
        except (TypeError, ValueError):
            value = parse_number(resp.value)
    ref = float(answer)
    # только относительный допуск 2%: эталон всегда > 0 (нулевые значения в задания не берутся)
    ok = value is not None and abs(value - ref) <= 0.02 * abs(ref)
    return {"item_id": item_id, "nutrient": nutrient, "unit": unit, "trap": trap or "none",
            "value": value, "answer": ref, "correct": bool(ok),
            "rel_err": None if value is None else abs(value - ref) / abs(ref), "error": err}


@kbench.task(name="russian-grocery-portion-math")
def portion_benchmark(llm, df) -> float:
    with kbench.client.enable_cache():
        runs = portion_item.evaluate(llm=[llm], evaluation_data=df, n_jobs=4, timeout=900,
                                     on_failure="continue", remove_run_files=True)
    r = pd.DataFrame([x for x in runs.as_dataframe().result if isinstance(x, dict)])
    n_total = len(df)
    n_lost = n_total - len(r)
    n_failed = (int(r.error.notna().sum()) if len(r) else 0) + n_lost
    print(f"ответов: {n_total - n_failed} из {n_total}, технических сбоев после повторов: {n_failed}")
    if len(r) < n_total:   # потерянные задания считаем неверными, а не выбрасываем
        lost = df[~df.item_id.isin(r.item_id)]
        r = pd.concat([r, pd.DataFrame({"item_id": lost.item_id, "nutrient": lost.nutrient, "unit": lost.unit,
                                        "trap": lost.trap.replace("", "none"), "value": None,
                                        "answer": lost.answer.astype(float), "correct": False,
                                        "rel_err": None, "error": "lost"})], ignore_index=True)
    complete = 1 - (r.error.notna().sum() / n_total)
    if complete < 0.95:
        print(f"ВНИМАНИЕ: прогон неполный ({complete:.0%}) - балл ненадёжен, перезапустите")
    print("accuracy by trap:", r.groupby("trap").correct.mean().round(3).to_dict())
    print("accuracy by unit:", r.groupby("unit").correct.mean().round(3).to_dict())
    print("no number in answer:", int(r.value.isna().sum()))
    wrong = r[~r.correct & r.value.notna()]
    if len(wrong):
        ratio = (wrong.value / wrong.answer).round(3)
        print("typical wrong ratio (answer / reference):", ratio.value_counts().head(6).to_dict())
    score = float(r.correct.mean())
    print(f"SCORE = {score:.3f}")
    return score


# %%
run = portion_benchmark.run(kbench.llm, items)
run
