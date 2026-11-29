# Задача 2 «Пересчёт на порцию»: из nutrients_usda.csv (только значения USDA SR Legacy) делаем задания
# «в 100 г вот столько -> сколько в такой-то порции». Правильный ответ вычисляется точно, ручная проверка не нужна.
#   python bench_portion_build.py --usda nutrients_usda.csv --n 120
import argparse
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--usda", default="nutrients_usda.csv")
ap.add_argument("--n", type=int, default=120)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="bench_portion.csv")
args = ap.parse_args()
rng = np.random.default_rng(args.seed)

u = pd.read_csv(args.usda, encoding="utf-8-sig")
u = u[u["источник"].astype(str).str.startswith("USDA") & u.fdc_id.notna() & ~u.fdc_id.astype(str).str.contains("&")]
u = u[u["usda_описание"].notna()].reset_index(drop=True)

# (колонка, как показываем, единица в таблице)
NUTR = [("ккал", "энергия", "ккал"), ("белки", "белки", "г"), ("жиры", "жиры", "г"), ("углеводы", "углеводы", "г"),
        ("пищевые волокна", "пищевые волокна", "г"), ("натрий", "натрий", "мг"), ("кальций, мг", "кальций", "мг"),
        ("железо, мг", "железо", "мг"), ("калий, мг", "калий", "мг"), ("витамин c, мг", "витамин C", "мг"),
        ("витамин d, мкг", "витамин D", "мкг"), ("витамин b12, мкг", "витамин B12", "мкг")]
BASIC = NUTR[:4]


def portion():
    """(текст порции, граммы)"""
    k = rng.integers(5)
    if k == 0:
        g = int(rng.choice([35, 60, 85, 120, 150, 180, 230, 275, 330]))
        return f"порция {g} г", g
    if k == 1:
        kg = float(rng.choice([0.25, 0.35, 0.4, 0.45, 0.6, 0.75, 1.2]))
        return f"{str(kg).replace('.', ',')} кг", kg * 1000
    if k == 2:
        n, each = int(rng.choice([2, 3, 4, 5])), int(rng.choice([25, 40, 55, 70, 90]))
        return f"{n} шт. по {each} г", n * each
    if k == 3:
        pack = int(rng.choice([180, 200, 250, 300, 400, 500]))
        frac, ftxt = [(0.5, "половина"), (0.25, "четверть"), (0.75, "три четверти")][rng.integers(3)]
        return f"{ftxt} упаковки (в упаковке {pack} г)", pack * frac   # не «половина упаковки 180 г»: читается и как «половина = 180 г»
    g = int(rng.choice([15, 20, 30, 45]))
    return f"{g} г", g


rows = []
order = rng.permutation(len(u))
for i in order:
    if len(rows) >= args.n:
        break
    r = u.loc[i]
    avail = [n for n in NUTR if pd.notna(r[n[0]]) and float(r[n[0]]) > 0]
    if len(avail) < 5:
        continue
    col, label, unit = avail[rng.integers(len(avail))]
    shown = list(dict.fromkeys([n for n in BASIC if n in avail] +
                               [avail[j] for j in rng.permutation(len(avail))][:3] + [(col, label, unit)]))
    ptxt, grams = portion()
    value = float(r[col]) * grams / 100
    ask_unit = unit
    # ловушки единиц: энергия в кДж, миллиграммы в граммах
    t = rng.random()
    if col == "ккал" and t < 0.35:
        value *= 4.184; ask_unit = "кДж"
    elif col in ("натрий", "калий, мг", "кальций, мг") and t < 0.35:
        value /= 1000; ask_unit = "г"
    table = "; ".join(f"{lab} {float(r[c]):g} {un}" for c, lab, un in shown)
    rows.append(dict(item_id=f"p{len(rows):03d}", name=r["Категория"].rsplit(" ", 1)[0] if any(ch.isdigit() for ch in r["Категория"].split(" ")[-1]) else r["Категория"],
                     record=r["usda_описание"], fdc_id=int(float(r.fdc_id)), per100=table, nutrient=label,
                     unit=ask_unit, portion=ptxt, grams=grams, answer=float(f"{value:.10g}"),   # 10 значащих цифр: округление сдвигало границу допуска
                     trap={"кДж": "kJ", "г": "mg->g"}.get(ask_unit, "") if ask_unit != unit else ""))
df = pd.DataFrame(rows)
df.to_csv(args.out, index=False, encoding="utf-8-sig")
print(f"{len(df)} заданий -> {args.out}")
print(df.nutrient.value_counts().to_dict())
print("ловушки:", df.trap.replace("", "нет").value_counts().to_dict())
print(df[["name", "nutrient", "unit", "portion", "answer"]].head(8).to_string())
