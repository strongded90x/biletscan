"""
app.py — local web app for reviewing ticket scans and exporting amounts to Excel.

Run:
    pip install -r requirements.txt        (and install Tesseract + rus, see README)
    python app.py
    open http://127.0.0.1:8000

Drop your scans (.jpg/.png/.tif/...) into the ./input folder. Everything runs
on your machine — no data leaves the computer.
"""

import json
from pathlib import Path

from fastapi import FastAPI, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel

from extract import extract_fields
from report import build_report

BASE = Path(__file__).resolve().parent
INPUT_DIR = BASE / "input"
OUTPUT_DIR = BASE / "output"
TEMPLATE = BASE / "Shablon.xlsx"
STATE_FILE = OUTPUT_DIR / "review_state.json"
EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}

INPUT_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Сканы → Excel")

# ---- in-memory caches -----------------------------------------------------
def _scan_dir() -> list[Path]:
    return sorted(p for p in INPUT_DIR.iterdir() if p.suffix.lower() in EXTS)


_files: list[Path] = _scan_dir()
_ocr_cache: dict[str, dict] = {}          # filename -> raw extraction result
_state: dict[str, dict] = {}              # filename -> confirmed/edited record

if STATE_FILE.exists():
    _state = json.loads(STATE_FILE.read_text(encoding="utf-8"))


def _save_state():
    STATE_FILE.write_text(json.dumps(_state, ensure_ascii=False, indent=2), encoding="utf-8")


def _rescan() -> bool:
    """Re-read the input folder so scans added (via the UI or Explorer) show up
    without a restart. Caches are keyed by filename, so they survive reordering."""
    global _files
    found = _scan_dir()
    if [p.name for p in found] != [p.name for p in _files]:
        _files = found
        return True
    return False


def _extract(idx: int) -> dict:
    name = _files[idx].name
    if name not in _ocr_cache:
        _ocr_cache[name] = extract_fields(str(_files[idx]))
    return _ocr_cache[name]


class SaveBody(BaseModel):
    idx: int
    amount: str = ""
    currency: str = ""
    date: str = ""
    number: str = ""
    route: str = ""


# ---- API ------------------------------------------------------------------
@app.get("/api/items")
def items():
    _rescan()                                   # pick up scans added since startup
    out = []
    for i, f in enumerate(_files):
        rec = _state.get(f.name)
        out.append({"idx": i, "file": f.name,
                    "confirmed": bool(rec and rec.get("confirmed")),
                    "amount": (rec or {}).get("amount", ""),
                    "route": (rec or {}).get("route", ""),
                    "status": (rec or {}).get("status", "")})
    return {"items": out, "total": len(_files)}


@app.get("/api/item/{idx}")
def item(idx: int):
    if not (0 <= idx < len(_files)):
        return JSONResponse({"error": "out of range"}, status_code=404)
    f = _files[idx]
    saved = _state.get(f.name)
    if saved:                                   # already reviewed -> return saved values
        return {"idx": idx, "file": f.name, "saved": True, **saved}
    res = _extract(idx)
    fl = res["fields"]
    return {
        "idx": idx, "file": f.name, "saved": False, "status": res["status"],
        "amount": fl["amount"]["value"], "currency": fl["amount"]["currency"],
        "date": fl["date"]["value"], "number": fl["number"]["value"], "route": fl["route"]["value"],
        "conf": {k: fl[k].get("confidence") for k in fl},
        "conf_pct": {k: fl[k].get("conf_pct") for k in fl},
        "ocr_conf": res.get("ocr_conf"),
        "notes": {k: fl[k].get("note") for k in fl if fl[k].get("note")},
    }


@app.get("/api/image/{idx}")
def image(idx: int):
    if not (0 <= idx < len(_files)):
        return JSONResponse({"error": "out of range"}, status_code=404)
    # The URL is keyed by position, but the file at a position can change when
    # scans are added/removed. Force revalidation so the browser never serves a
    # stale image for a reused index.
    return FileResponse(_files[idx], headers={"Cache-Control": "no-cache"})


@app.post("/api/upload")
async def upload(files: list[UploadFile]):
    """Save uploaded scans into ./input so users can add them without opening a
    file explorer. Non-image files are skipped; name clashes get a numeric suffix."""
    saved = []
    for uf in files:
        name = Path(uf.filename or "").name             # strip any path components
        if not name or Path(name).suffix.lower() not in EXTS:
            continue
        dest = INPUT_DIR / name
        stem, suf, n = dest.stem, dest.suffix, 1
        while dest.exists():                            # don't clobber existing scans
            dest = INPUT_DIR / f"{stem}_{n}{suf}"
            n += 1
        dest.write_bytes(await uf.read())
        saved.append(dest.name)
    _rescan()
    return {"ok": True, "saved": saved, "total": len(_files)}


@app.post("/api/save")
def save(body: SaveBody):
    f = _files[body.idx]
    _state[f.name] = {
        "amount": body.amount, "currency": body.currency, "date": body.date,
        "number": body.number, "route": body.route, "confirmed": True, "status": "ok",
    }
    _save_state()
    return {"ok": True}


@app.post("/api/export")
def export():
    """Render reviewed tickets into the official Shablon.xlsx report. Only files
    that have been reviewed (saved) become rows — the template has no place for a
    "not checked" flag, so blank scans are skipped instead of left as empty rows."""
    tickets = [
        {
            "date": rec.get("date", ""),
            "route": rec.get("route", ""),
            "number": rec.get("number", ""),
            "amount": rec.get("amount", ""),
        }
        for f in _files
        if (rec := _state.get(f.name))
    ]
    out = OUTPUT_DIR / "Otchet.xlsx"
    res = build_report(TEMPLATE, out, tickets)
    return {"ok": True, "path": str(out), "rows": res["rows"], "overflow": res["overflow"]}


@app.get("/", response_class=HTMLResponse)
def index():
    return (BASE / "static" / "index.html").read_text(encoding="utf-8")


if __name__ == "__main__":
    import threading
    import webbrowser
    import uvicorn

    url = "http://127.0.0.1:8000"
    print("\n  BiletScan — распознавание билетов и перенос сумм в Excel")
    print(f"  Сканов в папке input: {len(_files)}")
    print(f"  Откройте {url}  (браузер откроется автоматически).")
    print("  Чтобы выйти — закройте это окно.\n")
    threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=8000)
