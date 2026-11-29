# Пилот бенчмарка «Русское название продукта → запись USDA». Шаг 1: черновик заданий для ручной проверки.
#
# Запуск из папки finediet-bot (там лежит nutrients_usda.csv):
#   python bench_build.py --zip "ПУТЬ\FoodData_Central_sr_legacy_food_csv_2018-04.zip"
# Результат: bench_review.csv (открывается в Excel) - его нужно просмотреть и заполнить колонку «оценка».
#
# Три вида заданий:
#   match - в вариантах есть запись, выбранная в датасете (+ 4 правдоподобные ошибки: та же основа,
#           другое состояние - сырое/готовое, сухое/приготовленное, с сахаром/без, другая жирность…)
#   none  - то же задание, но правильная запись и всё очень похожее на неё убраны: верный ответ «нет подходящей»
#   ask   - слишком общее название («каша», «колбаса»): верный ответ «нужно уточнить»
import argparse
import glob
import io
import os
import re
import zipfile
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--usda", default="nutrients_usda.csv")
ap.add_argument("--zip", default=None, help="архив SR Legacy (CSV)")
ap.add_argument("--n_match", type=int, default=140)
ap.add_argument("--n_none", type=int, default=25)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="bench_review.csv")
args = ap.parse_args()
rng = np.random.default_rng(args.seed)
LETTERS = "ABCDE"

# ---------------- USDA SR Legacy ----------------
zp = args.zip or next(iter(sorted(glob.glob("**/*sr_legacy*csv*.zip", recursive=True) +
                                  glob.glob("../**/*sr_legacy*csv*.zip", recursive=True))), None)
assert zp and os.path.exists(zp), "не найден архив SR Legacy - укажи --zip ПУТЬ"


def open_zip(path):
    z = zipfile.ZipFile(path)
    if not any(n.lower().endswith("food.csv") for n in z.namelist()):
        inner = [n for n in z.namelist() if n.lower().endswith(".zip")]
        if inner:
            return zipfile.ZipFile(io.BytesIO(z.read(inner[0])))
    return z


def member(z, name):
    m = next((n for n in z.namelist() if re.split(r"[\\/]", n)[-1].lower() == name), None)
    return pd.read_csv(io.BytesIO(z.read(m)), low_memory=False) if m else None


with open_zip(zp) as z:
    food = member(z, "food.csv")
    cats = member(z, "food_category.csv")
food = food[food.data_type == "sr_legacy_food"][["fdc_id", "description", "food_category_id"]].copy()
food["fdc_id"] = food.fdc_id.astype(int)
if cats is not None:
    food = food.merge(cats[["id", "description"]].rename(columns={"id": "food_category_id", "description": "usda_group"}),
                      on="food_category_id", how="left")
else:
    food["usda_group"] = ""
food["words"] = food.description.str.lower().str.findall(r"[a-z]+").apply(set)
food["head"] = food.description.str.lower().str.split(",").str[0].str.strip()
BRAND = re.compile(r"[A-Z]{3,}|'S\b|\bINC\b")
food = food[~food.description.str.contains(BRAND)].reset_index(drop=True)
DESC = dict(zip(food.fdc_id, food.description))
print(f"SR Legacy: {len(food)} записей (без брендов)")

# ---------------- датасет сопоставлений ----------------
u = pd.read_csv(args.usda)
u = u[u.fdc_id.notna()].copy()
u["fdc_id"] = u.fdc_id.astype(str)
u = u[~u.fdc_id.str.contains("&")]                      # смеси - несколько записей, в пилот не берём
u["fdc_id"] = pd.to_numeric(u.fdc_id, errors="coerce")
u = u[u.fdc_id.isin(DESC)].copy()                       # только SR Legacy (Foundation - в следующей версии)
u["fdc_id"] = u.fdc_id.astype(int)
u["name"] = u["Категория"].str.replace(r"\s+\d+(\.\d+)+\s*$", "", regex=True).str.strip()  # убрать коды справочника
u = u.drop_duplicates("name")
print(f"категорий с одной записью SR Legacy: {len(u)}")

LOCAL = re.compile(r"сыр[оа]к|кефир|ряженк|варенец|простокваш|творо|сметан|пельмен|вареник|гречк|гречн|квас|сушк|баранк|"
                   r"варень|сгущ|блин|сало|пряник|зефир|пастил|халв|сельд|селёд|икр|морс|кисел|сырник|"
                   r"тушён|тушен|докторск|сардельк|ватрушк|пирож|окрошк|винегрет|борщ|щи\b|солян|голубц|"
                   r"манн|пшён|пшен|перлов|ячнев|ржан|бородин|батон|сушёны|кулич|мацони|айран|тан\b", re.I)
u["локальный"] = np.where(u.name.str.contains(LOCAL), "да", "нет")

# ---------------- подбор правдоподобных ошибок ----------------
STATE = [({"raw"}, {"cooked", "boiled", "roasted", "baked", "fried", "braised", "broiled", "stewed", "steamed"}),
         ({"dry", "uncooked"}, {"cooked", "prepared"}),
         ({"unsweetened"}, {"sweetened"}), ({"sweetened"}, {"unsweetened"}),
         ({"whole"}, {"skim", "lowfat", "nonfat", "reduced"}),
         ({"with"}, {"without"}), ({"without"}, {"with"}),
         ({"salted"}, {"unsalted"}), ({"unsalted"}, {"salted"}),
         ({"canned"}, {"frozen", "raw"}), ({"frozen"}, {"canned", "raw"})]


def jacc(a, b):
    return len(a & b) / max(len(a | b), 1)


def distractors(fid, exclude_close=0.0, k=4):
    g = food[food.fdc_id == fid].iloc[0]
    pool = food[food.fdc_id != fid].copy()
    pool["j"] = pool.words.apply(lambda w: jacc(w, g.words))
    if exclude_close:                                   # для заданий «none»: убираем всё почти такое же
        pool = pool[(pool.j < exclude_close) & (pool.head != g.head)]
    pool = pool[pool.j < 0.95]
    out = []
    same_head = pool[pool["head"] == g["head"]].sort_values("j", ascending=False)
    # 1) другое состояние той же основы
    for a, b in STATE:
        if a & g.words:
            flip = same_head[same_head.words.apply(lambda w: bool(w & b))]
            if len(flip):
                out.append(int(flip.iloc[0].fdc_id))
                break
    # 2) ближайшие по словам с той же основой
    for f in same_head.fdc_id:
        if len(out) >= 2:
            break
        if f not in out:
            out.append(int(f))
    # 3) ближайшие по словам вообще (другая основа)
    for f in pool.sort_values("j", ascending=False).fdc_id:
        if len(out) >= 3:
            break
        if f not in out:
            out.append(int(f))
    # 4) та же группа USDA, случайно
    grp = pool[(pool.usda_group == g.usda_group) & ~pool.fdc_id.isin(out)]
    while len(out) < k and len(grp):
        f = int(grp.sample(1, random_state=int(rng.integers(1e9))).fdc_id.iloc[0])
        out.append(f)
        grp = grp[grp.fdc_id != f]
    return out[:k]


rows = []
# ---------------- match ----------------
n_loc = min(int(args.n_match * 0.4), (u["локальный"] == "да").sum())
pick = pd.concat([u[u["локальный"] == "да"].sample(n_loc, random_state=args.seed),
                  u[u["локальный"] == "нет"].sample(min(args.n_match - n_loc, (u["локальный"] == "нет").sum()),
                                                    random_state=args.seed)])
rest = u.drop(pick.index)
for _, r in pick.iterrows():
    opts = [r.fdc_id] + distractors(r.fdc_id)
    order = rng.permutation(len(opts))
    opts = [opts[i] for i in order]
    rows.append(dict(тип_задания="match", название=r["name"], группа=r["группа"], локальный=r["локальный"],
                     правильный=LETTERS[opts.index(r.fdc_id)], правильное_описание=DESC[r.fdc_id],
                     **{L: DESC[f] for L, f in zip(LETTERS, opts)}, **{f"fdc_{L}": f for L, f in zip(LETTERS, opts)}))
# ---------------- none ----------------
for _, r in rest.sample(min(args.n_none, len(rest)), random_state=args.seed + 1).iterrows():
    opts = distractors(r.fdc_id, exclude_close=0.5, k=5)
    if len(opts) < 5:
        continue
    opts = [opts[i] for i in rng.permutation(5)]
    rows.append(dict(тип_задания="none", название=r["name"], группа=r["группа"], локальный=r["локальный"],
                     правильный="NONE", правильное_описание=f"(убрано) {DESC[r.fdc_id]}",
                     **{L: DESC[f] for L, f in zip(LETTERS, opts)}, **{f"fdc_{L}": f for L, f in zip(LETTERS, opts)}))
# ---------------- ask ----------------
ASK = {
    "каша": ["oats cooked", "buckwheat cooked", "millet cooked", "rice white cooked", "semolina"],
    "колбаса": ["bologna", "salami", "frankfurter", "sausage pork", "liverwurst"],
    "сыр": ["cheese cheddar", "cheese mozzarella", "cheese cream", "cheese feta", "cheese swiss"],
    "сок": ["orange juice", "apple juice", "tomato juice", "grape juice", "pineapple juice"],
    "йогурт": ["yogurt plain whole", "yogurt fruit", "yogurt greek", "yogurt vanilla", "yogurt plain skim"],
    "рыба": ["fish salmon", "fish cod", "fish herring", "fish pollock", "fish tuna"],
    "мясо": ["beef ground", "pork loin", "lamb leg", "veal", "chicken breast"],
    "печенье": ["cookies butter", "cookies oatmeal", "cookies chocolate chip", "crackers", "cookies shortbread"],
    "конфеты": ["candies milk chocolate", "candies caramels", "candies hard", "candies fudge", "marshmallows"],
    "крупа": ["buckwheat groats", "rice white", "millet raw", "barley pearled raw", "oats"],
    "масло": ["butter salted", "oil sunflower", "oil olive", "oil vegetable", "margarine"],
    "соус": ["catsup", "mayonnaise", "soy sauce", "sauce pasta", "barbecue sauce"],
    "суп": ["soup chicken noodle", "soup tomato", "soup vegetable", "soup beef", "soup pea"],
    "консервы": ["fish tuna canned", "beans canned", "corn canned", "peas canned", "beef canned"],
    "хлопья": ["cereals corn flakes", "cereals oats", "granola", "rice crisp", "wheat flakes"],
    "напиток": ["carbonated cola", "fruit punch", "tea", "coffee", "energy drink"],
    "молочный продукт": ["milk whole", "kefir", "yogurt plain", "cheese cottage", "cream sour"],
    "фарш": ["beef ground raw", "pork ground raw", "chicken ground raw", "turkey ground raw", "lamb ground raw"],
    "орехи": ["nuts almonds", "nuts walnuts", "peanuts", "nuts cashew", "nuts hazelnuts"],
    "сухофрукты": ["raisins", "apricots dried", "prunes", "dates", "figs dried"],
}


def find_one(q, used):
    ws = q.split()
    hit = food[food.words.apply(lambda w: all(x in w for x in ws)) & ~food.fdc_id.isin(used)]
    return int(hit.loc[hit.description.str.len().idxmin()].fdc_id) if len(hit) else None


for name, qs in ASK.items():
    opts = []
    for q in qs:
        f = find_one(q, opts)
        if f is not None:
            opts.append(f)
    if len(opts) < 4:
        print(f"  ask «{name}»: нашлось только {len(opts)} вариантов - пропускаю")
        continue
    opts = [opts[i] for i in rng.permutation(len(opts))]
    rows.append(dict(тип_задания="ask", название=name, группа="", локальный="нет", правильный="ASK",
                     правильное_описание="(название слишком общее)",
                     **{L: DESC[f] for L, f in zip(LETTERS, opts)}, **{f"fdc_{L}": f for L, f in zip(LETTERS, opts)}))

df = pd.DataFrame(rows)
df.insert(0, "item_id", [f"g{i:03d}" for i in range(len(df))])
df["оценка"] = ""            # заполнить: точное / близкое / заменитель / спорное / убрать
df["ещё_верные"] = ""        # другие допустимые буквы через запятую, если есть (например "B,D")
df["комментарий"] = ""
df.to_csv(args.out, index=False, encoding="utf-8-sig")


def to_excel(df, path):
    """Тот же черновик, но удобный для ручной проверки: выпадающий список оценок, перенос строк,
    правильный вариант подсвечен зелёным, служебные колонки скрыты."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation
    cols = ["item_id", "тип_задания", "название", "правильный", "оценка", "ещё_верные", "комментарий",
            "A", "B", "C", "D", "E", "правильное_описание", "локальный", "группа"] + [f"fdc_{L}" for L in LETTERS]
    cols = [c for c in cols if c in df.columns]
    widths = {"item_id": 7, "тип_задания": 9, "название": 30, "правильный": 9, "оценка": 13, "ещё_верные": 10,
              "комментарий": 22, "A": 34, "B": 34, "C": 34, "D": 34, "E": 34, "правильное_описание": 34,
              "локальный": 9, "группа": 16}
    wb = Workbook()
    ws = wb.active
    ws.title = "проверка"
    ws.append(cols)
    for _, r in df[cols].iterrows():
        ws.append(["" if pd.isna(v) else (int(v) if isinstance(v, (np.integer,)) else v) for v in r.tolist()])
    green, yellow = PatternFill("solid", fgColor="C6EFCE"), PatternFill("solid", fgColor="FFF2CC")
    for j, c in enumerate(cols, 1):
        cell = ws.cell(1, j)
        cell.font = Font(bold=True)
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[get_column_letter(j)].width = widths.get(c, 10)
        if c.startswith("fdc_"):
            ws.column_dimensions[get_column_letter(j)].hidden = True
    ci = {c: j for j, c in enumerate(cols, 1)}
    for i in range(2, len(df) + 2):
        ws.row_dimensions[i].height = 62
        for j in range(1, len(cols) + 1):
            ws.cell(i, j).alignment = Alignment(wrap_text=True, vertical="top")
        gold_letter = ws.cell(i, ci["правильный"]).value
        if gold_letter in LETTERS:
            ws.cell(i, ci[gold_letter]).fill = green
        ws.cell(i, ci["оценка"]).fill = yellow
        ws.cell(i, ci["название"]).font = Font(bold=True)
    dv = DataValidation(type="list", formula1='"точное,близкое,заменитель,спорное,убрать"', allow_blank=True)
    ws.add_data_validation(dv)
    col = get_column_letter(ci["оценка"])
    dv.add(f"{col}2:{col}{len(df) + 1}")
    ws.freeze_panes = "D2"
    ws.auto_filter.ref = ws.dimensions
    # лист с подсказкой
    h = wb.create_sheet("как проверять")
    for line in [
        "Зелёным подсвечен вариант, выбранный в датасете. Жёлтая колонка «оценка» - выпадающий список:",
        "  точное - та же еда;  близкое - отличия не важны для питания (жирность 3,2% против 3,25%);",
        "  заменитель - похожий, но другой продукт (круглый рис против длиннозёрного);",
        "  спорное - однозначно выбрать нельзя;  убрать - задание плохое.",
        "«ещё_верные» - буквы других допустимых вариантов через запятую (например: B,D).",
        "Задания none: проверь, что среди A-E нет подходящего (если есть - «убрать»).",
        "Задания ask: проверь, что название правда слишком общее (если нет - «убрать»).",
        "Для none и ask оценку можно не ставить - нужна только при «убрать».",
        "Сохраняй как обычный .xlsx, имя файла не меняй.",
    ]:
        h.append([line])
    h.column_dimensions["A"].width = 120
    wb.save(path)


xlsx = os.path.splitext(args.out)[0] + ".xlsx"
to_excel(df, xlsx)
print(f"\nготово: {xlsx} (для проверки в Excel) и {args.out}")
print(df.groupby(["тип_задания", "локальный"]).size().to_string())
