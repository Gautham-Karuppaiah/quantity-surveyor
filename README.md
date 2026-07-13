# qs-automation

Assisted quantity takeoff for construction drawings — find and count repeated symbols across PDF sheets, a job estimators otherwise do by hand.

Import PDF drawings, mark a symbol once, and the tool locates every other instance across the page. Break the sheet into sections and zones for per-area counts, then export to a spreadsheet. The estimator stays in the loop and reviews every result.

![QS Automation main window](full.png)

## Features

- **Mark once, count everywhere** — mark a symbol and the tool finds every other instance on the page, at any rotation; you review and correct the results
- **Background removal** — strips out the grey linework, leaving just the symbols so they're easy to see and count
- **Sections & zones** — split a sheet into named areas (rectangle or polygon) for per-area counts, and track what's finished as you go
- **Fast on big sheets** — large drawings open instantly and pan smoothly
- **Spreadsheet export** — one-click xlsx, laid out as a bill of quantities
- **Single-file projects** — everything saved in one `.qsproj`, source PDFs included

## Download

Windows: grab `QSAutomation.exe` from [releases](../../releases). Single file, no install.

## Run from source

Python 3.13.

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python main.py
```

## Stack

- **PyQt6** — desktop UI
- **PyMuPDF** — vector extraction and page/crop rendering for counting
- **pypdfium2** — tiled display rendering (releases the GIL, so tiles render off the UI thread)
- **pikepdf** — vector background removal at the PDF token level
- **NumPy / OpenCV** — image ops and the raster-matching fallback
- **SQLAlchemy + SQLite** — project persistence
- **XlsxWriter** — spreadsheet export

## Planned

- Text filter: use OCR-detected text positions as an additional spatial pre-filter on match candidates
- Parts-based matching for more accurate detection of multi-component symbols
- Web port with collaborative markup
