# qs-automation

Desktop app for marking up engineering drawings and counting what's on them.

Load a set of PDFs, mark the things that need counting, split a sheet into zones, and export the totals as a spreadsheet. Marking can be done by hand, or automatically: box one symbol and it finds the rest of them on the page.

Windows build in [releases](../../releases), or [run from source](#run-from-source).

![QS Automation main window](media/hero.png)

## Demo

### Counting

Box a symbol, and the rest of them on the page are found and marked.

<video src="https://github.com/user-attachments/assets/edcd1625-86e5-45bc-9b80-c1aa7e204793" controls width="960"></video>

### Marking by hand

Click to place a marker. Hotkeys switch the active legend entry.

<video src="https://github.com/user-attachments/assets/71683909-d6dc-40bd-a557-581be865bcc4" controls width="960"></video>

### Background removal

Grey linework off, and back on.

<video src="https://github.com/user-attachments/assets/15ed4553-2bf3-4217-a6dc-fc525e798691" controls width="960"></video>

### Export

Counts written out as xlsx, broken down by section and zone.

![spreadsheet export](media/export.png)

## Features

- Automatic counting. Box a symbol and it finds the others on the page, rotated and mirrored copies included.
- Manual marking, with hotkeys to switch the active legend entry.
- Sections and zones. Split a sheet into named areas, each carrying its own counts.
- Multiple drawings per project, organised into folders, with pages marked off as they're finished.
- Background removal. Drops the grey linework so only the symbols are left, and the page stays vector.
- Export to xlsx, laid out as a bill of quantities and broken down by section and zone.
- Single-file projects. One `.qsproj` with the source PDFs stored inside it.

## How the counting works

Matching runs on the PDF's vector geometry. A drawing is already a list of lines and curves, so nothing is rasterised anywhere in the counting path.

1. **Template.** Boxing a symbol builds a template out of the lines inside the box.
2. **Vote.** Every template line votes for poses the symbol could sit at, keyed on its length, curvature and colour. Votes that agree on a position and rotation cluster into candidate poses.
3. **Refine.** Each candidate is fitted to the ink under it with point-to-line ICP.
4. **Grade.** Points are sampled along the template and measured against the nearest ink running at a compatible angle.
5. **Arbitrate.** Overlapping candidates compete for the ink underneath them. Whichever explains more of it wins, and if two explain exactly the same ink, the more complete match takes it.
6. **Verify.** The template is split into connected chains of lines, and a match is kept only if every chain is present at that pose.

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

- PyQt6 for the desktop UI.
- PyMuPDF for vector extraction, and for the page and crop rendering the counter runs on.
- pypdfium2 for tiled display rendering. It releases the GIL, so tiles render off the UI thread.
- pikepdf for background removal at the PDF token level.
- NumPy and OpenCV for image ops and the raster matching fallback.
- SQLAlchemy and SQLite for project persistence.
- XlsxWriter for spreadsheet export.

## Planned

- Review pass. Split matches into confident hits, obvious junk, and an uncertain band, so only the uncertain ones need looking at.
- Counting by text label as well as by symbol, using the text already embedded in the PDF.
- Template cleanup, for trimming stray ink out of a symbol after marking.
- Background precompute, so a page is indexed ahead of the count.
- Web port with collaborative markup.
