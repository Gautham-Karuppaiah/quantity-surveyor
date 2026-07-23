# qs-automation

Assisted quantity takeoff for construction drawings. It finds and counts repeated symbols across PDF sheets, a job estimators otherwise do by hand.

Import PDF drawings, mark a symbol once, and the tool locates every other instance on the page. Break the sheet into sections and zones for per-area counts, then export to a spreadsheet. Every result is yours to review and correct before it's final.

![QS Automation main window](full.png)

## Features

- **Mark once, count everywhere.** Mark a symbol and the tool finds the rest on the page, including rotated and mirrored copies. You review and correct the results.
- **Background removal.** Strips the grey linework so only the symbols are left, which makes them easier to see and count.
- **Sections & zones.** Split a sheet into named areas (rectangle or polygon) for per-area counts, and track what's finished as you go.
- **Fast on big sheets.** Large drawings open right away and pan smoothly.
- **Spreadsheet export.** One-click xlsx, laid out as a bill of quantities.
- **Single-file projects.** Everything lives in one `.qsproj`, source PDFs included.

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

- **PyQt6** for the desktop UI.
- **PyMuPDF** for vector extraction and page/crop rendering used by the counter.
- **pypdfium2** for tiled display rendering. It releases the GIL, so tiles render off the UI thread.
- **pikepdf** for vector background removal at the PDF token level.
- **NumPy / OpenCV** for image ops and the raster-matching fallback.
- **SQLAlchemy + SQLite** for project persistence.
- **XlsxWriter** for spreadsheet export.

## Planned

- Text filter: use OCR-detected text positions as an extra spatial pre-filter on match candidates.
- Review pass: sort matches into confident hits, obvious junk, and an uncertain middle band, so your review time goes only to the ones that genuinely need a look.
- Web port with collaborative markup.
