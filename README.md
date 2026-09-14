# Timetable Parser

Parses timetable PDFs into structured JSON using a camelot + pdfplumber hybrid:
camelot supplies the page table structure where detectable, and pdfplumber word
positions supply candidate text and room-band fallback.

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Pass `--report path/to/report.json` when you want a parsing diagnostics report.

## Usage

```bash
python parse_timetable.py samples/newweek1.pdf -o samples/newweek1.parsed.json
```

The report is optional and is not created unless `--report` is supplied.
