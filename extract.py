"""
extract.py — local OCR + field extraction for scanned tickets.

Pipeline per image:
    preprocess once (deskew + smart-scale to ~300dpi), then build TWO image
    variants — a sharpened grayscale (LSTM usually reads this best) and an
    adaptive-binarized one (better on uneven lighting / faint print)
      -> Tesseract OCR (rus+eng, LSTM, fully offline) over the variants at a
         couple of page-segmentation modes; the run with the highest
         char-weighted word confidence wins (stops early on a clean read)
      -> rule-based extraction of: сумма, дата, номер, маршрут
      -> per-field digit re-OCR (whitelisted) for the amount/number
      -> per-field confidence taken from Tesseract's real per-word confidence
      -> an overall status (ok / review)

Field extraction understands both Russian and international tickets: Russian,
English and compact (``23Feb2026``) dates; totals printed with or without
decimals/currency; and airport codes that OCR rendered in Cyrillic look-alikes.

The OCR engine lives in `ocr_doc`. If your real scans are noisy photographs and
Tesseract still struggles, swap that function for EasyOCR/PaddleOCR — the field
extractors only need its {text, lines, line_objs, words, image} output.
"""

import os
import re
import shutil

import numpy as np
import pytesseract
from pytesseract import Output
from PIL import Image, ImageOps, ImageFilter

# Locate the Tesseract engine, in priority order:
#   1. a "Tesseract-OCR" folder shipped next to the app (portable build) — its
#      tessdata sits beside the binary, so it's found automatically;
#   2. tesseract already on PATH;
#   3. the default Windows install locations.
_here = os.path.dirname(os.path.abspath(__file__))
_bundled = os.path.join(_here, "Tesseract-OCR", "tesseract.exe")
if os.path.exists(_bundled):
    pytesseract.pytesseract.tesseract_cmd = _bundled
elif shutil.which("tesseract") is None:
    for _cand in (r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                  r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"):
        if os.path.exists(_cand):
            pytesseract.pytesseract.tesseract_cmd = _cand
            break

LANG = "rus+eng"
PSMS = (6, 4)             # uniform block / single column — both keep word order
TARGET_LONG = 2200        # long side after scaling (~300dpi for a full-page ticket)
CLEAN_CHARS, CLEAN_CONF = 20, 80   # a read this good ends the search after one pass
ROUGH_CONF = 62           # below this, try the alternate page-segmentation mode too

# Shared Tesseract config: LSTM engine, a DPI hint (helps the internal scaler)
# and preserved inter-word spaces (keeps "label: value" layouts intact).
def _cfg(psm: int) -> str:
    return f"--oem 1 --psm {psm} --dpi 300 -c preserve_interword_spaces=1"


# --------------------------------------------------------------------------
# preprocessing
# --------------------------------------------------------------------------

def _scale(im: Image.Image) -> Image.Image:
    """Resize so the long side is ~TARGET_LONG px: upscale small scans (Tesseract
    wants ~300dpi), gently downscale oversized photos. Blind ×3 upscaling of an
    already-large screenshot only wastes memory and blurs edges."""
    w, h = im.size
    factor = TARGET_LONG / max(w, h)
    factor = max(0.5, min(factor, 4.0))
    if abs(factor - 1.0) < 0.05:
        return im
    return im.resize((max(1, round(w * factor)), max(1, round(h * factor))), Image.LANCZOS)


def _deskew(im: Image.Image) -> Image.Image:
    """Straighten small in-plane rotation. The skew angle is the one that, after
    rotation, maximises the variance of the horizontal ink profile (text rows
    line up). Searched on a downscaled copy for speed, applied once at full res."""
    arr = np.asarray(im, dtype=np.float32)
    ink = (arr < arr.mean()).astype(np.uint8) * 255
    small = Image.fromarray(ink)
    sw, sh = small.size
    step = max(1, max(sw, sh) // 600)
    if step > 1:
        small = small.resize((max(1, sw // step), max(1, sh // step)), Image.NEAREST)
    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(-5.0, 5.01, 0.5):
        rot = np.asarray(small.rotate(angle, resample=Image.NEAREST, fillcolor=0), dtype=np.float32)
        rows = rot.sum(axis=1)
        score = float(np.square(np.diff(rows)).sum())
        if score > best_score:
            best_score, best_angle = score, float(angle)
    if abs(best_angle) < 0.5:
        return im
    return im.rotate(best_angle, resample=Image.BICUBIC, fillcolor=255, expand=True)


def _local_mean(a: np.ndarray, block: int) -> np.ndarray:
    """Mean over a (block×block) window per pixel, via an integral image — O(N),
    border-clamped. Used for adaptive thresholding."""
    h, w = a.shape
    ii = np.pad(a.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    r = block // 2
    ys = np.arange(h)
    xs = np.arange(w)
    y0 = np.clip(ys - r, 0, h)[:, None]
    y1 = np.clip(ys + r + 1, 0, h)[:, None]
    x0 = np.clip(xs - r, 0, w)[None, :]
    x1 = np.clip(xs + r + 1, 0, w)[None, :]
    area = (y1 - y0) * (x1 - x0)
    total = ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]
    return total / area


def _otsu(a: np.ndarray) -> int:
    hist = np.bincount(a.ravel(), minlength=256).astype(np.float64)
    w = hist.cumsum()
    mu = (hist * np.arange(256)).cumsum()
    total, mu_t = w[-1], mu[-1]
    wf = total - w
    with np.errstate(divide="ignore", invalid="ignore"):
        mb = mu / w
        mf = (mu_t - mu) / wf
        between = w * wf * (mb - mf) ** 2
    between[~np.isfinite(between)] = 0
    return int(np.argmax(between))


def _binarize(im: Image.Image) -> Image.Image:
    """Adaptive (mean-C) threshold — robust to uneven lighting in photos. Falls
    back to global Otsu if the adaptive result is degenerate (almost all ink or
    almost none), which can happen on flat/clean renders."""
    a = np.asarray(im)
    block = max(15, (min(a.shape) // 30) | 1)
    out = np.where(a > _local_mean(a, block) - 10, 255, 0).astype(np.uint8)
    ink = 1.0 - out.mean() / 255.0
    if not (0.01 < ink < 0.5):
        t = _otsu(a)
        out = np.where(a > t, 255, 0).astype(np.uint8)
    return Image.fromarray(out, mode="L")


def _prep_base(im: Image.Image) -> Image.Image:
    """Geometry + tone normalisation shared by every OCR variant: grayscale,
    scale to ~300dpi, deskew, autocontrast. Both variants build on this, so the
    word coordinates are identical across them (re-OCR crops stay valid)."""
    im = im.convert("L")
    im = _scale(im)
    im = _deskew(im)
    return ImageOps.autocontrast(im)


def _variant_gray(base: Image.Image) -> Image.Image:
    """Denoised, sharpened grayscale — Tesseract's LSTM usually reads continuous
    tone better than a hard black/white image, especially on photos."""
    g = base.filter(ImageFilter.MedianFilter(size=3))
    return g.filter(ImageFilter.UnsharpMask(radius=2, percent=120, threshold=3))


def _variant_bw(base: Image.Image) -> Image.Image:
    """Adaptive-binarized — wins on faint print and uneven lighting."""
    return _binarize(base.filter(ImageFilter.MedianFilter(size=3)))


def preprocess(im: Image.Image) -> Image.Image:
    """Backwards-compatible single-image preprocess (the binarized variant)."""
    return _variant_bw(_prep_base(im))


# --------------------------------------------------------------------------
# OCR  (best of several image variants × page-segmentation modes)
# --------------------------------------------------------------------------

def _words_from_data(data: dict) -> list[dict]:
    out = []
    for i, txt in enumerate(data["text"]):
        if not txt or not txt.strip():
            continue
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            conf = -1.0
        out.append({
            "text": txt, "conf": conf,
            "left": int(data["left"][i]), "top": int(data["top"][i]),
            "width": int(data["width"][i]), "height": int(data["height"][i]),
            "line": (int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i])),
        })
    return out


def _build_lines(words: list[dict]):
    """Group words back into text lines (preserving order), returning the joined
    text and, per line, the indices of the words that compose it."""
    groups, order = {}, []
    for idx, w in enumerate(words):
        key = w["line"]
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(idx)
    line_objs = []
    for key in order:
        idxs = groups[key]
        text = " ".join(words[i]["text"] for i in idxs)
        if text.strip():
            line_objs.append({"text": text, "words": idxs})
    return "\n".join(lo["text"] for lo in line_objs), line_objs


def _ocr_pass(image: Image.Image, psm: int) -> list[dict]:
    data = pytesseract.image_to_data(
        image, lang=LANG, config=_cfg(psm), output_type=Output.DICT)
    return _words_from_data(data)


def _score(words: list[dict]):
    """(char count, char-weighted mean confidence) for an OCR run."""
    valid = [w for w in words if w["conf"] >= 0 and w["text"].strip()]
    chars = sum(len(w["text"]) for w in valid)
    conf = sum(w["conf"] * len(w["text"]) for w in valid) / chars if chars else -1.0
    return chars, conf


def _pick(runs: list[dict]) -> dict:
    """Best run = highest char-weighted confidence among runs carrying a
    comparable amount of *real* text. 'Amount of text' is weighted by confidence
    (≈ Σ conf·len), not raw character count: that way a mode returning a few
    clean words can't beat one that read the whole ticket, and a noisy variant
    that fragments the background into many low-confidence tokens can't inflate
    its character count to evict a cleaner, higher-confidence run from the pool."""
    def weight(r):
        return r["chars"] * max(r["conf"], 0.0)
    max_w = max((weight(r) for r in runs), default=0.0)
    pool = [r for r in runs if weight(r) >= 0.6 * max_w] or runs
    return max(pool, key=lambda r: r["conf"])


def ocr_doc(path: str) -> dict:
    """Run OCR over a sharpened-grayscale and an adaptive-binarized variant and
    keep the best run. The schedule is staged so quality costs no more time than
    a scan needs: a clean grayscale read finishes in one pass; otherwise both
    variants are compared at the primary PSM (two passes); and only a genuinely
    rough best read falls back to the alternate page-segmentation mode on the
    better variant (a third pass)."""
    base = _prep_base(Image.open(path))
    variants = [("gray", _variant_gray(base)), ("bw", _variant_bw(base))]
    runs = []

    def run(name, vimg, psm):
        words = _ocr_pass(vimg, psm)
        chars, conf = _score(words)
        runs.append({"words": words, "chars": chars, "conf": conf,
                     "image": vimg, "name": name, "psm": psm})
        return runs[-1]

    # pass 1 — grayscale at the primary PSM (usually the LSTM's favourite)
    first = run("gray", variants[0][1], PSMS[0])
    if not (first["chars"] >= CLEAN_CHARS and first["conf"] >= CLEAN_CONF):
        # pass 2 — the other variant, same PSM; keep whichever read better
        run("bw", variants[1][1], PSMS[0])
        best = _pick(runs)
        # pass 3 — still rough: the alternate PSM, only on the better variant
        if best["conf"] < ROUGH_CONF:
            bv = next(v for n, v in variants if n == best["name"])
            run(best["name"], bv, PSMS[1])

    best = _pick(runs)
    text, line_objs = _build_lines(best["words"])
    return {
        "text": text,
        "lines": [lo["text"] for lo in line_objs],
        "line_objs": line_objs,
        "words": best["words"],
        "image": best["image"],
        "mean_conf": best["conf"],
        "variant": f"{best['name']}/psm{best['psm']}",
    }


def ocr_text(path: str, **_) -> str:
    """Backwards-compatible plain-text helper."""
    return ocr_doc(path)["text"]


# --------------------------------------------------------------------------
# word-box helpers — real confidence + whitelisted digit re-OCR
# --------------------------------------------------------------------------

def _bbox(words, idxs):
    xs0 = [words[i]["left"] for i in idxs]
    ys0 = [words[i]["top"] for i in idxs]
    xs1 = [words[i]["left"] + words[i]["width"] for i in idxs]
    ys1 = [words[i]["top"] + words[i]["height"] for i in idxs]
    return min(xs0), min(ys0), max(xs1), max(ys1)


def _conf_of(words, idxs):
    """Char-weighted mean Tesseract confidence (0–100) over the given words."""
    idxs = [i for i in idxs if words[i]["conf"] >= 0 and words[i]["text"].strip()]
    if not idxs:
        return None
    num = sum(words[i]["conf"] * len(words[i]["text"]) for i in idxs)
    den = sum(len(words[i]["text"]) for i in idxs)
    return round(num / den) if den else None


def _reocr(image: Image.Image, idxs, words, whitelist: str, psm: int = 7) -> str:
    """Re-OCR just the region of the given words, restricted to `whitelist`
    characters and a single-line PSM — far more reliable for pure digits."""
    if not idxs:
        return ""
    x0, y0, x1, y1 = _bbox(words, idxs)
    pad = 6
    crop = image.crop((max(0, x0 - pad), max(0, y0 - pad), x1 + pad, y1 + pad))
    crop = crop.resize((crop.width * 2, crop.height * 2), Image.LANCZOS)
    cfg = f"{_cfg(psm)} -c tessedit_char_whitelist={whitelist}"
    return pytesseract.image_to_string(crop, lang="eng", config=cfg).strip()


_DIGIT_FIX = str.maketrans({
    "O": "0", "o": "0", "О": "0", "о": "0", "D": "0",
    "l": "1", "I": "1", "|": "1", "i": "1",
    "З": "3", "з": "3", "B": "8", "Б": "6", "S": "5", "g": "9",
})


def _digits_only(s: str) -> str:
    return re.sub(r"\D", "", s.translate(_DIGIT_FIX))


# Cyrillic letters that look identical to Latin ones — OCR with rus+eng often
# tags Latin airport/fare codes as Cyrillic. Map them back before matching codes.
_CYR2LAT = str.maketrans({
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O",
    "Р": "P", "С": "C", "Т": "T", "У": "Y", "Х": "X",
})


def _latinize(s: str) -> str:
    return s.translate(_CYR2LAT)


# --------------------------------------------------------------------------
# money / date helpers
# --------------------------------------------------------------------------

# Month tokens matched EXACTLY (not by prefix) so ordinary words that merely
# begin with a month stem — "maybe", "junior", "separate", "майка" — are not
# mistaken for months. Covers English abbreviations + full names and the Russian
# abbreviation / nominative / genitive forms that actually appear on tickets.
_MONTH_TOKENS = {
    1:  ("jan", "january", "янв", "январь", "января"),
    2:  ("feb", "february", "фев", "февраль", "февраля"),
    3:  ("mar", "march", "мар", "март", "марта"),
    4:  ("apr", "april", "апр", "апрель", "апреля"),
    5:  ("may", "май", "мая"),
    6:  ("jun", "june", "июн", "июнь", "июня"),
    7:  ("jul", "july", "июл", "июль", "июля"),
    8:  ("aug", "august", "авг", "август", "августа"),
    9:  ("sep", "sept", "september", "сен", "сент", "сентябрь", "сентября"),
    10: ("oct", "october", "окт", "октябрь", "октября"),
    11: ("nov", "november", "ноя", "нояб", "ноябрь", "ноября"),
    12: ("dec", "december", "дек", "декабрь", "декабря"),
}
MONTHS = {tok: num for num, toks in _MONTH_TOKENS.items() for tok in toks}


def _month_num(word: str):
    return MONTHS.get(word.lower().strip(". "))


CURRENCIES = ["RUB", "РУБ", "USD", "EUR", "UZS", "СУМ", "₽"]
CUR_MAP = {"РУБ": "RUB", "СУМ": "UZS", "₽": "RUB"}

# Money = a number with a 2-decimal part (5768.00 / 1 974,00), OR a bare
# integer immediately followed by a currency (5768 RUB).
_MONEY_DEC = re.compile(r"\d[\d  ]*[.,]\d{2}(?!\d)(?![./-]\d)")
_MONEY_CUR = re.compile(r"(?<![.,\d])(\d[\d  ]*\d|\d)\s*(?:RUB|РУБ|USD|EUR|UZS|СУМ|₽)", re.I)
_CUR = re.compile(r"(RUB|РУБ|USD|EUR|UZS|СУМ|₽)", re.I)

# Bare integer (>= 3 digits, optional thousands spaces). Only trusted on a line
# that carries a strong "grand total" label — elsewhere it would grab phone
# numbers, ticket numbers, flight numbers, etc.
_BARE_INT = re.compile(r"(?<![.,\d])(\d[\d  ]{2,}\d|\d{3,})(?![.,\d])")


def _to_amount(raw: str):
    """'1 974,00' -> 1974.0 ; '5768.00' -> 5768.0 ; returns float or None."""
    s = raw.replace(" ", "").replace(" ", "")
    if "," in s and "." in s:           # last separator is the decimal one
        s = s.replace(",", "") if s.rfind(".") > s.rfind(",") else s.replace(".", "").replace(",", ".")
    elif "," in s:
        s = s.replace(",", ".")
    try:
        return round(float(s), 2)
    except ValueError:
        return None


def _amounts_in(line: str):
    """All (value, currency) pairs found on a line."""
    out, seen = [], set()
    for m in list(_MONEY_DEC.finditer(line)) + list(_MONEY_CUR.finditer(line)):
        span = (m.start(), m.end())
        if span in seen:
            continue
        seen.add(span)
        val = _to_amount(m.group(1) if m.re is _MONEY_CUR else m.group())
        if val is None:
            continue
        tail = line[m.end(): m.end() + 6]
        head = line[max(0, m.start() - 6): m.start()]
        cur_m = _CUR.search(tail) or _CUR.search(head)   # currency adjoins the number
        cur = cur_m.group().upper() if cur_m else ""
        out.append((val, CUR_MAP.get(cur, cur)))
    return out


def _fmt(v: float) -> str:
    return f"{v:,.2f}".replace(",", " ")          # 5768.00 -> '5 768.00'


def _find_dates(text):
    """All dates in the text as (position, 'DD.MM.YYYY'). Handles Russian and
    English month names, the compact '23Feb2026' form, and numeric DD.MM.YYYY."""
    found = []
    # day + month-word + year:  "13 August 2024" / "03 Июля 2014" / "23Feb2026"
    for m in re.finditer(r"(?<!\d)(\d{1,2})\s*([A-Za-zА-Яа-яёЁ]{3,9})\.?\s*(\d{4})(?!\d)", text):
        mon = _month_num(m.group(2))
        if mon and 1 <= int(m.group(1)) <= 31:
            found.append((m.start(), f"{int(m.group(1)):02d}.{mon:02d}.{m.group(3)}"))
    # numeric DD.MM.YYYY / DD-MM-YYYY / DD/MM/YYYY
    for m in re.finditer(r"(?<!\d)(\d{1,2})[.\-/](\d{1,2})[.\-/](\d{4})(?!\d)", text):
        d, mo = int(m.group(1)), int(m.group(2))
        if 1 <= d <= 31 and 1 <= mo <= 12:
            found.append((m.start(), f"{d:02d}.{mo:02d}.{m.group(3)}"))
    found.sort(key=lambda x: x[0])
    return found


# --------------------------------------------------------------------------
# field extractors  -> each returns {"value", "confidence", "conf_pct", "note"?}
# --------------------------------------------------------------------------

# Strong total labels: the number on the line IS the grand total, trustworthy
# enough to accept even a bare integer (no decimals / no currency printed).
TOTAL_STRONG = ("полная стоим", "общая стоим", "всего к оплате", "итого к оплате",
                "total amount", "к оплате", "итого:")
# Weak labels: accept only a properly money-shaped value (decimal or currency).
TOTAL_WEAK = ("стоимост", "итог", "всего", "total", "сумма")


def _digit_words(words, idxs):
    """Words in a line that carry the numeric value (digits + separators)."""
    return [i for i in idxs if re.search(r"\d", words[i]["text"])]


def _line_words_in(lo, words, lo_start, lo_end):
    """Word indices of `lo` overlapping the character span [lo_start, lo_end) of
    its joined text (lines are joined with single spaces, so offsets are exact).
    Lets us re-OCR exactly the matched number, not every digit on the line."""
    pos, sel = 0, []
    for wi in lo["words"]:
        end = pos + len(words[wi]["text"])
        if pos < lo_end and end > lo_start:
            sel.append(wi)
        pos = end + 1                     # +1 for the joining space
    return sel


def _money_matches(line):
    """(start, end, value) for every money-shaped token on a line."""
    out = []
    for m in list(_MONEY_DEC.finditer(line)) + list(_MONEY_CUR.finditer(line)):
        v = _to_amount(m.group(1) if m.re is _MONEY_CUR else m.group())
        if v is not None:
            out.append((m.start(), m.end(), v))
    return out


def _bare_ints(line):
    """(start, end, value) for bare integers on a line that could be a money
    total: 3–10 digits. Longer runs are phone / ticket / booking numbers, never
    amounts, and must not be mistaken for a total."""
    out = []
    for m in _BARE_INT.finditer(line):
        digits = re.sub(r"\D", "", m.group(1))
        if not (3 <= len(digits) <= 10):
            continue
        v = _to_amount(m.group(1))
        if v is not None:
            out.append((m.start(), m.end(), v))
    return out


def extract_total(line_objs, words, image):
    # 'Эквивалент тарифа' is a non-payable reference (the fare shown in another
    # currency); exclude it from the largest-amount comparison too, or a bigger
    # equivalent would wrongly downgrade a correct strong-anchor total.
    all_amounts = [a for lo in line_objs
                   if "эквивалент" not in lo["text"].lower()
                   for a in _amounts_in(lo["text"])]
    max_val = max((v for v, _ in all_amounts), default=None)

    def result(lo, span, val, cur, semantic, base_note=None):
        sel = _line_words_in(lo, words, *span) if span else _digit_words(words, lo["words"])
        conf_pct = _conf_of(words, sel or lo["words"])
        note = base_note
        refined = _reocr(image, sel, words, "0123456789.,") if sel else ""
        rv = _to_amount(refined) if refined else None
        if rv is not None and abs(rv - val) > 0.01:
            if max_val is not None and abs(rv - max_val) < 0.01:
                val = rv                       # whitelisted pass agrees with the largest amount
            else:
                note = f"OCR-варианты суммы разошлись: {_fmt(val)} / {_fmt(rv)} — проверьте"
        return {"value": _fmt(val), "currency": cur, "confidence": semantic,
                "conf_pct": conf_pct, **({"note": note} if note else {})}

    def best_on_line(lo, allow_bare, anchor_end=None):
        """The line's most likely total + its (start, end) span and currency.
        Money-shaped tokens win by value; for a bare integer (no decimals or
        currency) we take the one nearest the total label rather than the
        largest, since OCR often merges a booking/phone column onto the total's
        line and that identifier can be the numerically larger number."""
        money = _money_matches(lo["text"])
        if money:
            s, e, v = max(money, key=lambda x: x[2])
            cur = next((c for vv, c in _amounts_in(lo["text"]) if abs(vv - v) < 0.01 and c), "")
            return (s, e), v, cur
        if allow_bare:
            bare = _bare_ints(lo["text"])
            if bare:
                if anchor_end is not None:
                    after = [b for b in bare if b[0] >= anchor_end] or bare
                    s, e, v = min(after, key=lambda b: abs(b[0] - anchor_end))
                else:
                    s, e, v = max(bare, key=lambda b: b[2])
                return (s, e), v, ""
        return None

    # pass 1 — strong total label: trust even a bare integer next to the label
    for lo in line_objs:
        low = lo["text"].lower()
        if "эквивалент" in low:
            continue
        matched = next((a for a in TOTAL_STRONG if a in low), None)
        if matched:
            anchor_end = low.find(matched) + len(matched)
            hit = best_on_line(lo, allow_bare=True, anchor_end=anchor_end)
            if hit:
                span, val, cur = hit
                semantic = "high" if max_val is None or val >= max_val - 0.01 else "medium"
                return result(lo, span, val, cur, semantic)

    # pass 2 — weak total label: money-shaped values only
    for lo in line_objs:
        low = lo["text"].lower()
        if any(a in low for a in TOTAL_WEAK) and "эквивалент" not in low:
            hit = best_on_line(lo, allow_bare=False)
            if hit:
                span, val, cur = hit
                semantic = "high" if max_val is not None and abs(val - max_val) < 0.01 else "medium"
                return result(lo, span, val, cur, semantic)

    # pass 3 — no label matched: take the largest money value, flagged for review
    if max_val is not None:
        cur = next((c for v, c in all_amounts if v == max_val and c), "")
        lo = next((lo for lo in line_objs
                   if any(abs(v - max_val) < 0.01 for _, _, v in _money_matches(lo["text"]))), None)
        if lo:
            span = next(((s, e) for s, e, v in _money_matches(lo["text"]) if abs(v - max_val) < 0.01), None)
            return result(lo, span, max_val, cur, "low",
                          base_note="сумма не привязана к метке «Общая стоимость» — проверьте")
        return {"value": _fmt(max_val), "currency": cur, "confidence": "low", "conf_pct": None,
                "note": "сумма не привязана к метке «Общая стоимость» — проверьте"}
    return {"value": "", "currency": "", "confidence": "low", "conf_pct": None,
            "note": "сумма не найдена"}


_ISSUE_ANCHOR = re.compile(
    r"дата\s+выдачи|дата\s+выписк|дата\s+заказа|дата\s+оформлен|"
    r"order\s+date|issue\s+date|date\s*/\s*sana", re.I)


def extract_date(text, line_objs, words):
    dates = _find_dates(text)
    if not dates:
        return {"value": "", "confidence": "low", "conf_pct": None, "note": "дата не найдена"}
    anchor = _ISSUE_ANCHOR.search(text)
    issue = None
    if anchor:
        after = [d for pos, d in dates if pos >= anchor.start()]
        issue = after[0] if after else None
    primary = issue or dates[0][1]
    others = sorted({d for _, d in dates} - {primary})
    note = f"в билете есть и другие даты: {', '.join(others)}" if others else None
    # confidence: the line that holds this date (match its day/year digits)
    day, year = primary[:2], primary[6:]
    conf_pct = None
    for lo in line_objs:
        digs = _digits_only(lo["text"])
        if day.lstrip("0") in lo["text"] and year in digs:
            conf_pct = _conf_of(words, _digit_words(words, lo["words"]) or lo["words"])
            break
    return {"value": primary, "confidence": "high" if issue else "medium",
            "conf_pct": conf_pct, **({"note": note} if note else {})}


def extract_ticket_number(line_objs, text, words, image):
    def build(lo, m, semantic, base_note=None):
        sel = _line_words_in(lo, words, m.start(), m.end())
        conf_pct = _conf_of(words, sel or lo["words"])
        rawd = re.sub(r"\D", "", m.group())
        refined = _digits_only(_reocr(image, sel, words, "0123456789")) if sel else ""
        value, note = rawd, base_note
        if refined and len(refined) == len(rawd) and refined != rawd:
            value, note = refined, f"цифры уточнены: {rawd} → {refined}"   # same length: trust whitelist
        return {"value": value, "confidence": semantic, "conf_pct": conf_pct,
                **({"note": note} if note else {})}

    for lo in line_objs:
        low = lo["text"].lower()
        if "билет" in low and ("номер" in low or "№" in low):
            m = re.search(r"\d[\d ]{8,16}\d", lo["text"])
            if m:
                return build(lo, m, "medium")
    for lo in line_objs:                          # fallback: any long digit run
        m = re.search(r"\b\d{10,16}\b", lo["text"])
        if m:
            return build(lo, m, "low", base_note="номер взят без привязки к метке")
    return {"value": "", "confidence": "low", "conf_pct": None, "note": "номер не найден"}


# Route extraction, in order of trust:
_FARE_ANCHOR = re.compile(
    r"строка\s+расчет|расчет[аы]?\s+тариф|fare\s+(?:information|calculation|basis)", re.I)
# fare-string code pair: "MOW MU BJS ..." (origin, 2-char carrier, destination).
# A trailing non-letter lookahead (not \b) so the destination code may abut its
# fare amount, as in the canonical IATA string "MOW SU BER104.70NUC...".
_FARE_PAIR = re.compile(r"\b([A-Z]{3})\s+[A-Z0-9]{2}\s+([A-Z]{3})(?![A-Z])")
# the same pair but immediately followed by a fare amount — distinguishes a real
# fare string from company names ("AIR BIZ AVIATION...") when there's no anchor.
_FARE_PAIR_NUM = re.compile(r"\b([A-Z]{3})\s+[A-Z0-9]{2}\s+([A-Z]{3})(?=[\s.]*\d)")
_PAREN_CODE = re.compile(r"\(\s*([A-Z]{3})\s*\)")
# "City — City" / "City - City" on its own line (no digits), e.g. "Москва — Баку"
_CITY_PAIR = re.compile(r"^([^\d]{2,28}?)\s+[—–-]\s+([^\d]{2,28}?)$")
# field labels that also form "Label — Value" lines — never a route
_CITY_STOP = ("тариф", "класс", "статус", "багаж", "бронир", "имя", "фамил",
              "пассажир", "форма", "сбор", "скидк", "итог", "стоим", "сумма",
              "документ", "номер", "терминал", "оплат", "рейс",
              "class", "fare", "name", "operated", "passenger", "status",
              "baggage", "booking", "terminal", "duration", "seat", "gate")


def extract_route(text, line_objs, words):
    lat_text = _latinize(text)

    def conf_for(*codes):
        for lo in line_objs:
            lat = _latinize(lo["text"])
            if all(c in lat for c in codes):
                return _conf_of(words, lo["words"])
        return None

    # 1) fare-calculation line — the most authoritative origin/destination codes
    for lo in line_objs:
        if _FARE_ANCHOR.search(lo["text"]):
            m = _FARE_PAIR.search(_latinize(lo["text"]))
            if m and m.group(1) != m.group(2):
                return {"value": f"{m.group(1)} → {m.group(2)}", "confidence": "high",
                        "conf_pct": _conf_of(words, lo["words"])}

    # 2) a fare-string code pair followed by a fare amount (no anchor needed)
    m = _FARE_PAIR_NUM.search(lat_text)
    if m and m.group(1) != m.group(2):
        return {"value": f"{m.group(1)} → {m.group(2)}", "confidence": "medium",
                "conf_pct": conf_for(m.group(1), m.group(2))}

    # 3) two airport codes in parentheses on one line: "...(SVO) - ...(PKX)"
    for lo in line_objs:
        codes = _PAREN_CODE.findall(_latinize(lo["text"]))
        if len(codes) >= 2 and codes[0] != codes[-1]:
            return {"value": f"{codes[0]} → {codes[-1]}", "confidence": "medium",
                    "conf_pct": _conf_of(words, lo["words"])}

    # 4) a plain "City — City" pair on its own line — only when both sides look
    #    like place names (capitalised, no field-label keyword), so a
    #    "Label — Value" line such as "Тариф — Эконом" is not read as a route
    for lo in line_objs:
        cm = _CITY_PAIR.match(lo["text"].strip())
        if cm:
            a = cm.group(1).strip(" .,-—–")
            b = cm.group(2).strip(" .,-—–")
            la, lb = a.lower(), b.lower()
            if (2 <= len(a) <= 28 and 2 <= len(b) <= 28 and la != lb
                    and a[:1].isupper() and b[:1].isupper()
                    and not any(s in la or s in lb for s in _CITY_STOP)):
                return {"value": f"{a} → {b}", "confidence": "low",
                        "conf_pct": _conf_of(words, lo["words"]),
                        "note": "маршрут по названиям городов — проверьте"}

    return {"value": "", "confidence": "low", "conf_pct": None,
            "note": "маршрут не распознан — заполните вручную"}


# --------------------------------------------------------------------------
# top-level
# --------------------------------------------------------------------------

def _blend(semantic: str, pct) -> str:
    """Fold real OCR confidence into the semantic label: low OCR confidence can
    only downgrade a field, never upgrade it."""
    if pct is None:
        return semantic
    if pct < 55:
        return "low"
    if pct < 75 and semantic == "high":
        return "medium"
    return semantic


def extract_fields(path: str) -> dict:
    doc = ocr_doc(path)
    words, image = doc["words"], doc["image"]
    line_objs, text = doc["line_objs"], doc["text"]

    fields = {
        "amount": extract_total(line_objs, words, image),
        "date": extract_date(text, line_objs, words),
        "number": extract_ticket_number(line_objs, text, words, image),
        "route": extract_route(text, line_objs, words),
    }
    for f in fields.values():
        f["confidence"] = _blend(f["confidence"], f.get("conf_pct"))

    status = "ok" if fields["amount"]["confidence"] == "high" else "review"
    return {"fields": fields, "status": status, "ocr_conf": round(doc["mean_conf"])}


if __name__ == "__main__":
    import json
    import sys
    p = sys.argv[1] if len(sys.argv) > 1 else "input/jelektronnyj_aviabilet.jpg"
    print(json.dumps(extract_fields(p), ensure_ascii=False, indent=2))
