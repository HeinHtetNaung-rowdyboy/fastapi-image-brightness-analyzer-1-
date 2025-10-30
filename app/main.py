from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import cv2
import numpy as np
import os, time
from app.utils import analyze_image

app = FastAPI(title="FastAPI Image Brightness Analyzer")

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

app.mount("/results", StaticFiles(directory=RESULTS_DIR), name="results")

@app.post("/analyze/")
async def analyze_image_api(file: UploadFile = File(...)):
    if not (file.filename.endswith(".jpg") or file.filename.endswith(".png")):
        raise HTTPException(status_code=400, detail="Only .jpg and .png images are allowed.")
    
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    avg_brightness, brightest_val, darkest_val, brightest_pt, darkest_pt, processed_img = analyze_image(image)

    timestamp = int(time.time())
    output_filename = f"output_{timestamp}.png"
    output_path = os.path.join(RESULTS_DIR, output_filename)
    cv2.imwrite(output_path, processed_img)

    processed_image_url = f"http://localhost:8000/results/{output_filename}"

    return JSONResponse({
        "average_brightness": round(float(avg_brightness), 2),
        "brightest_point": brightest_pt,
        "darkest_point": darkest_pt,
        "brightest_value": int(brightest_val),
        "darkest_value": int(darkest_val),
        "processed_image_url": processed_image_url
    })

@app.get("/download/{filename}")
async def download_image(filename: str):
    file_path = os.path.join(RESULTS_DIR, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(file_path, media_type="image/png", filename=filename)
