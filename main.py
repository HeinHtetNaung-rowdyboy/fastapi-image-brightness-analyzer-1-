from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
import cv2
import os
import time

app = FastAPI(title="FastAPI Image Brightness Analyzer")

# Create results directory
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Serve static files (processed images)
app.mount("/results", StaticFiles(directory=RESULTS_DIR), name="results")

@app.post("/analyze/")
async def analyze_image(file: UploadFile = File(...)):
    # Check file extension
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in [".jpg", ".jpeg", ".png"]:
        return JSONResponse(status_code=400, content={"error": "Invalid file format. Only JPG or PNG allowed."})

    # Read file data
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if img is None:
        return JSONResponse(status_code=400, content={"error": "Could not read image."})

    # Convert to grayscale for brightness analysis
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Compute average brightness
    avg_brightness = float(np.mean(gray))

    # Find brightest and darkest pixel values and their coordinates
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(gray)

    # Mark the brightest and darkest points on the image
    marked_img = img.copy()
    cv2.circle(marked_img, max_loc, 8, (0, 0, 255), 2)  # Red for brightest
    cv2.circle(marked_img, min_loc, 8, (255, 0, 0), 2)  # Blue for darkest

    # Save processed image
    timestamp = int(time.time())
    output_filename = f"output_{timestamp}.png"
    output_path = os.path.join(RESULTS_DIR, output_filename)
    cv2.imwrite(output_path, marked_img)

    # Prepare JSON response
    response = {
        "average_brightness": round(avg_brightness, 2),
        "brightest_point": list(max_loc),
        "darkest_point": list(min_loc),
        "brightest_value": int(max_val),
        "darkest_value": int(min_val),
        "processed_image_url": f"http://localhost:8000/results/{output_filename}"
    }

    return JSONResponse(content=response)

@app.get("/")
def root():
    return {"message": "Welcome to FastAPI Image Brightness Analyzer! Visit /docs to test the API."}
