# Шаг 2: из проверенного bench_review.csv собрать bench_items.csv для бенчмарка + посчитать простые базовые линии.
#   python bench_finalize.py                 (читает bench_review.csv)
# Колонка «оценка»: точное / близкое / заменитель / спорное / убрать. Пустая оценка у match-задания = не проверено,
# такие задания не берём (ключ --allow-unreviewed берёт их как «точное» - только для пробного прогона).
import argparse
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--review", default=None, help="по умолчанию bench_review.xlsx, если есть, иначе .csv")
ap.add_argument("--out", default="bench_items.csv")
ap.add_argument("--allow-unreviewed", action="store_true")
args = ap.parse_args()
LETTERS = list("ABCDE")
QUALITY = {"точное": "exact", "близкое": "exact", "заменитель": "approx", "спорное": "ambiguous"}

def read_any(p):
    if p.lower().endswith((".xlsx", ".xlsm")):
        return pd.read_excel(p, sheet_name=0, dtype=str).fillna("")
    # Excel на русской Windows сохраняет CSV в cp1251 и с ";" - читаем любой вариант
    for enc in ["utf-8-sig", "cp1251"]:
        try:
            return pd.read_csv(p, dtype=str, keep_default_na=False, sep=None, engine="python", encoding=enc)
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"не удалось прочитать {p}")


import os
review = args.review or ("bench_review.xlsx" if os.path.exists("bench_review.xlsx") else "bench_review.csv")
print("читаю", review)
d = read_any(review)
for c in ["оценка", "ещё_верные", "комментарий"]:
    d[c] = d[c].astype(str).replace("nan", "") if c in d else ""
d["оценка"] = d["оценка"].str.strip().str.lower()
n0 = len(d)
d = d[d["оценка"] != "убрать"]
unrev = (d["тип_задания"] == "match") & (d["оценка"] == "")
if unrev.any() and not args.allow_unreviewed:
    print(f"не проверено match-заданий: {unrev.sum()} - пропускаю их (или запусти с --allow-unreviewed)")
    d = d[~unrev]
bad = d[(d["оценка"] != "") & ~d["оценка"].isin(QUALITY)]
assert bad.empty, f"непонятные оценки: {bad['оценка'].unique()} (нужно: {', '.join(QUALITY)} или убрать)"


def gold(r):
    if r["тип_задания"] == "none":
        return "NONE"
    if r["тип_задания"] == "ask":
        return "ASK"
    lat = str.maketrans("АВСЕавсе", "ABCEABCE")      # русские буквы, похожие на латинские, -> латиница
    extra = [x.strip().upper().translate(lat) for x in r["ещё_верные"].replace(";", ",").replace(" ", ",").split(",") if x.strip()]
    bad = [x for x in extra if x not in LETTERS]
    assert not bad, f"{r['item_id']}: в «ещё_верные» непонятные буквы {bad} (нужны A-E через запятую)"
    return "|".join(sorted(set([r["правильный"]] + extra)))


out = pd.DataFrame({
    "item_id": d["item_id"], "task": d["тип_задания"],
    "quality": np.where(d["тип_задания"] == "match", d["оценка"].map(QUALITY).fillna("exact"), d["тип_задания"]),
    "local": d["локальный"].map({"да": 1, "нет": 0}).fillna(0).astype(int),
    "name": d["название"], **{L: d[L] for L in LETTERS}, "gold": d.apply(gold, axis=1)})
out.to_csv(args.out, index=False, encoding="utf-8-sig")   # BOM: Excel и Блокнот покажут кириллицу правильно
print(f"заданий: {len(out)} из {n0}")
print(out.groupby(["task", "quality"]).size().to_string())

# ---------------- базовые линии ----------------
OPTS = LETTERS + ["NONE", "ASK"]
rand = out.gold.str.split("|").str.len() / len(OPTS)
short = out.apply(lambda r: min(LETTERS, key=lambda L: len(r[L]) if r[L] else 1e9), axis=1)
ok_short = [s in g.split("|") for s, g in zip(short, out.gold)]
out["_rand"], out["_short"] = rand, ok_short
print("\nбазовые линии (доля верных):")
print(out.groupby("task")[["_rand", "_short"]].mean().round(3).rename(
    columns={"_rand": "случайный ответ", "_short": "самое короткое описание"}).to_string())
