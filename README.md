# FastAPI Image Brightness Analyzer

This FastAPI application analyzes image brightness using OpenCV and NumPy.

## Features
- Upload `.jpg` or `.png` image
- Calculates:
  - Average brightness
  - Brightest & darkest pixel values + coordinates
- Highlights those points on image
- Saves result in `results/` directory
- Returns JSON response
- Testable via Swagger at `/docs`

## Run Locally
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Then open [http://localhost:8000/docs](http://localhost:8000/docs)
