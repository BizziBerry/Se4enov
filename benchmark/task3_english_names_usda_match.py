# %% [markdown]
# # Russian grocery products, English names → USDA records (pilot, companion task)
# The same 168 items as russian-grocery-usda-match, with the product names translated into English (recipe codes
# dropped). Comparing a model's score here with its score on the Russian names measures the language gap on the
# same products, options and references.
# Data: bizziberri/russian-grocery-categories-to-usda-nutrients (file bench_items_en.csv).
# Score = mean of three accuracies: match items with a clear reference (quality "exact"), none items, ask items.
# Substitute ("approx") and "ambiguous" match items are reported separately: for them NONE/ASK can be a fair answer.

# %%
import glob
import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import kaggle_benchmarks as kbench

os.environ["RENDER_SUBRUNS"] = "False"
path = (sorted(glob.glob("/kaggle/input/**/bench_items_en.csv", recursive=True)) or ["bench_items_en.csv"])[0]
items = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
items["local"] = items["local"].astype(int)
LETTERS = list("ABCDE")
print(path, len(items), items.groupby("task").size().to_dict())

PROMPT = """You help a nutrition app match grocery purchases to the USDA FoodData Central database.
A shopper bought this product in a Russian grocery store (the name has been translated into English):

    {name}

Assume the product is as sold in the store (dry grains, raw meat, etc.) unless the name says otherwise.
Which USDA record matches it best?

{options}
NONE) none of the records above is an acceptable match for this product
ASK) the name is too vague to choose (for example the kind of grain, meat or cheese is not stated) - the app must ask the user

Answer with exactly one of: A, B, C, D, E, NONE, ASK."""


@dataclass
class Choice:
    answer: str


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


CHOICE = re.compile(r"\b(NONE|ASK|[A-E])\b")   # буквы только заглавные: английский артикль «a» не должен стать ответом A


def parse_choice(text: str) -> str:
    """Вариант из ответа модели: «C», «C) ...», «Answer: C», рассуждение с **C** или с ответом в последней строке.
    Если вариантов несколько и ни один не выделен - INVALID (засчитывается как ошибка)."""
    t = re.sub(r"\b(none|ask)\b", lambda m: m.group(1).upper(), str(text or "").strip(), flags=re.I)
    if re.fullmatch(r"[*(\[ ]*(NONE|ASK|[A-E])[*)\].: ]*", t) or re.match(r"^[*(\[ ]*(NONE|ASK|[A-E])\)\s", t):
        return CHOICE.search(t).group(1)                                 # «C», «**C**», «C) Cheese, cottage»
    for pat in (r"\*\*\s*\(?(NONE|ASK|[A-E])\b",                      # выделено жирным
                r"(?i:answer|ответ|choice|вариант)\s*(?i:is|:|—|-)?\s*\(?\**(NONE|ASK|[A-E])\b"):
        found = re.findall(pat, t)
        if found:
            return found[-1]
    lines = [l for l in t.splitlines() if l.strip()]
    for chunk in (lines[-1] if lines else "", t):                        # последняя строка, затем весь ответ
        found = set(CHOICE.findall(chunk))
        if len(found) == 1:
            return found.pop()
    return "INVALID"


def normalize(a: str) -> str:
    return parse_choice(a)


# %%
@kbench.task(store_task=False)
def match_item(llm, item_id, task, quality, local, name, name_ru, A, B, C, D, E, gold, order) -> dict:
    texts = {L: t for L, t in zip(LETTERS, [A, B, C, D, E]) if t}
    letters_in = list(texts)
    # второй прогон с обратным порядком вариантов: проверяем, не зависит ли ответ от позиции
    shown = letters_in if order == "fwd" else letters_in[::-1]
    relabel = {new: old for new, old in zip(LETTERS, shown)}           # буква на экране -> исходная буква
    options = "\n".join(f"{new}) {texts[old]}" for new, old in relabel.items())
    prompt = PROMPT.format(name=name, options=options)
    resp, err = ask(llm, prompt, Choice)
    if resp is None:
        raw = "FAILED"
    elif isinstance(resp, str):
        raw = parse_choice(resp)
    else:
        raw = normalize(resp.answer)
    ans = relabel.get(raw, raw)                                           # обратно в исходные буквы
    return {"item_id": item_id, "task": task, "quality": quality, "local": int(local), "order": order,
            "answer": ans, "correct": ans in gold.split("|")}


@kbench.task(name="english-grocery-usda-match")
def grocery_benchmark(llm, df) -> float:
    rows = pd.concat([df.assign(order="fwd"), df.assign(order="rev")], ignore_index=True)
    with kbench.client.enable_cache():
        runs = match_item.evaluate(llm=[llm], evaluation_data=rows, n_jobs=4, timeout=900,   # медленные "думающие" модели (Gemma) тратят на вопрос больше 2 минут
                                   on_failure="continue", remove_run_files=True)
    res = runs.as_dataframe().result
    r = pd.DataFrame([x for x in res if isinstance(x, dict)])
    n_total = len(rows)
    if len(r) < n_total:   # потерянные вызовы считаем неверными ответами, а не выбрасываем
        got = set(zip(r.item_id, r.order)) if len(r) else set()
        lost = rows[[(i, o) not in got for i, o in zip(rows.item_id, rows.order)]]
        r = pd.concat([r, pd.DataFrame({"item_id": lost.item_id, "task": lost.task, "quality": lost.quality,
                                        "local": lost.local.astype(int), "order": lost.order,
                                        "answer": "FAILED", "correct": False})], ignore_index=True)
    n_failed = int((r.answer == "FAILED").sum())
    print(f"ответов: {n_total - n_failed} из {n_total}, технических сбоев после повторов: {n_failed}")
    if n_failed > 0.05 * n_total:
        print(f"ВНИМАНИЕ: прогон неполный ({1 - n_failed / n_total:.0%}) - балл ненадёжен, перезапустите")
    by_task = r.groupby("task").correct.mean()
    print("accuracy by task (all match items):", by_task.round(3).to_dict())
    m = r[r.task == "match"]
    if len(m):
        print("match by quality:", m.groupby("quality").correct.mean().round(3).to_dict())
        print("match local / common:", m.groupby("local").correct.mean().round(3).to_dict())
        abst = m.answer.isin(["NONE", "ASK"])
        letter = m.answer.isin(LETTERS)
        print("match: abstained (NONE/ASK) by quality:", m.assign(a=abst).groupby("quality").a.mean().round(3).to_dict())
        print("match: accuracy when a letter was chosen:", round(float(m[letter].correct.mean()), 3) if letter.any() else None)
    print("invalid answers:", int((r.answer == "INVALID").sum()))
    piv = r.pivot_table(index="item_id", columns="order", values="answer", aggfunc="first")
    if {"fwd", "rev"} <= set(piv.columns):
        print("same answer in both orders:", round(float((piv.fwd == piv.rev).mean()), 3))
    print("answer distribution:", r.answer.value_counts().to_dict())
    exact = r[(r.task == "match") & (r.quality == "exact")].correct.mean()
    score = float(np.mean([exact, by_task.get("none", np.nan), by_task.get("ask", np.nan)]))
    print(f"SCORE = mean(match exact {exact:.3f}, none {by_task.get('none', float('nan')):.3f}, "
          f"ask {by_task.get('ask', float('nan')):.3f}) = {score:.3f}")
    return score


# %%
run = grocery_benchmark.run(kbench.llm, items)
run
