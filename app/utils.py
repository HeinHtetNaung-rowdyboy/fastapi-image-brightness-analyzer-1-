import cv2
import numpy as np

def analyze_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    avg_brightness = np.mean(gray)

    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(gray)

    # Highlight brightest (red) and darkest (blue) points
    highlighted = image.copy()
    cv2.circle(highlighted, max_loc, 10, (0, 0, 255), 2)
    cv2.circle(highlighted, min_loc, 10, (255, 0, 0), 2)

    return avg_brightness, max_val, min_val, list(max_loc), list(min_loc), highlighted
