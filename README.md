# AI-Powered Customer Support Intelligence & Ticket Resolution System

**Organization:** Neirah Tech Solution  
**Stage:** Stage 1 – Minimal Project Initialization and Dataset Foundation

## Project Structure

```text
AI-Powered-Customer-Support/
├── data/
│   └── raw/
│       └── synthetic_support_tickets_v5.csv
├── src/
│   └── data/
│       ├── __init__.py
│       ├── loader.py
│       └── validation.py
├── scripts/
│   ├── inspect_dataset.py
│   └── validate_dataset.py
├── tests/
│   ├── test_loader.py
│   └── test_validation.py
├── reports/
├── .gitignore
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage

Inspect dataset profile (writes to `reports/`):

```powershell
python scripts/inspect_dataset.py
```

Validate dataset integrity and rules (writes to `reports/`):

```powershell
python scripts/validate_dataset.py
```

Run automated tests:

```powershell
pytest
```
