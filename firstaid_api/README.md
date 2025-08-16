# FirstAid API (Django + DRF + PostgreSQL + CNN/RBS)

Endpoints:
- `GET /api/users/`
- `GET /api/user-inputs/`
- `GET /api/injuries/`
- `GET /api/predictions/`
- `GET /api/advice/`
- `POST /api/predict/` (image and/or text)

## Quick Start (Fresh Setup)

```bash
# 1) Create & activate venv (Windows PowerShell)
python -m venv venv
venv\Scripts\activate

# 2) Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 3) Configure DB (PostgreSQL must have your provided schema already)
#    Optionally set env vars if DB creds differ:
#    set PGNAME=FirstAid-DB
#    set PGUSER=postgres
#    set PGPASSWORD=postgres
#    set PGHOST=localhost
#    set PGPORT=5432

# 4) Run server
python manage.py runserver
```

## Predict API

- Text only:
  ```bash
  curl -X POST http://127.0.0.1:8000/api/predict/            -H "Content-Type: application/json"            -d "{\"text\": \"I cut my finger\"}"
  ```

- Image only:
  ```bash
  curl -X POST http://127.0.0.1:8000/api/predict/            -F "image=@/path/to/image.jpg"
  ```

- Both (fusion):
  ```bash
  curl -X POST http://127.0.0.1:8000/api/predict/            -F "image=@/path/to/image.jpg"            -F "text=burn on my hand"
  ```

## Notes

- The CNN weights file should be saved at:
  `firstaid/ml/checkpoints/enhanced_cnn.pt`
  (Create the `checkpoints/` folder). If not present, the API still works for text.
- Models are `managed=False` so Django won't modify your existing tables.
- Severity is mapped to your PostgreSQL enum via `CharField` (values must be `low|moderate|high`).
- Confidence threshold is 0.6. Below that, the advice becomes **"seek professional help"**.
