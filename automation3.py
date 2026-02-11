import cv2
import pytesseract
import pandas as pd
import os
import re
from datetime import datetime, timedelta
import numpy as np

# --- CONFIGURATION ---
VIDEO_FOLDER = r"F:\New\JOS SIGNAL 2014 conv\1 FEB MAR 2014"
OUTPUT_FILE = "signal_analysis_results.csv"
DEBUG_FOLDER = "debug_crops"  # Images will be saved here for you to check
INTERVAL_SECONDS = 5

# POINT THIS TO YOUR INSTALLED TESSERACT EXE
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# --- UPDATE THESE WITH YOUR "WIDER" COORDINATES ---
# S_coords = (50, 200, 100, 40)
# Q_coords = (50, 300, 100, 40)
# BER_coords = (50, 400, 200, 30)  # Make sure this covers "Ber:..."
# PWR_coords = (250, 400, 150, 30) # Make sure this covers "PWR:..."
# CN_coords = (400, 400, 150, 30)  # Make sure this covers "CN:..."

S_coords = (150, 66, 11, 12)
Q_coords = (150, 86, 12, 11)
BER_coords = (13, 101, 42, 13)
PWR_coords = (55, 103, 57, 11)
CN_coords = (115, 104, 48, 10)

# Create debug folder if it doesn't exist
if not os.path.exists(DEBUG_FOLDER):
    os.makedirs(DEBUG_FOLDER)

def preprocess_image(img_crop):
    # Convert to grayscale
    gray = cv2.cvtColor(img_crop, cv2.COLOR_BGR2GRAY)
    # Resize (Zoom in 3x)
    gray = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    # Thresholding
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Add border
    thresh = cv2.copyMakeBorder(thresh, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=[255, 255, 255])
    return thresh

def extract_number_from_text(text, val_type):
    """
    Uses Regex to find the number inside the messy text.
    Example: "PWR: 46dBuV" -> 46.0
    """
    if not text: return None
    
    # Standard cleanups
    text = text.upper().replace('O', '0').replace('S', '5').replace('Z', '2').replace(',', '.')
    
    try:
        if val_type == "int":
            match = re.search(r'\d+', text)
            return int(match.group()) if match else None
            
        elif val_type == "float":
            # Finds numbers like 12.0 or 47
            matches = re.findall(r"[-+]?\d*\.\d+|\d+", text)
            if matches:
                # Usually the last number is the value (e.g. "CN 12.0")
                val = float(matches[-1])
                # Fix missing decimals (e.g. 1720 -> 17.2)
                if val > 1000: val /= 100
                elif val > 100: val /= 10
                return val
            return None
            
        elif val_type == "ber":
            # Looks for scientific notation: 1.0E-9
            match = re.search(r'(\d+\.?\d*\s*E\s*-?\s*\d+)', text)
            if match:
                return match.group(1).replace(' ', '')
            return None
    except:
        return None

def process_video(filepath, filename):
    results = []
    
    # 1. Parse Date/Time
    try:
        parts = filename.split('-')
        start_dt = datetime.strptime(parts[0] + parts[1], "%Y%m%d%H%M%S")
    except:
        print(f"Skipping {filename}: Bad name format")
        return []

    cap = cv2.VideoCapture(filepath)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0: return []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps
    
    print(f"Processing {filename}...")

    current_sec = 0
    while current_sec < duration_sec:
        cap.set(cv2.CAP_PROP_POS_MSEC, current_sec * 1000)
        ret, frame = cap.read()
        if not ret: break
        
        timestamp = start_dt + timedelta(seconds=current_sec)
        
        # --- ROI EXTRACTION & DEBUG ---
        
        def read_and_debug(coords, name, v_type):
            x, y, w, h = coords
            # Safety checks
            if x<0 or y<0 or x+w > frame.shape[1] or y+h > frame.shape[0]: return None
            
            roi = frame[y:y+h, x:x+w]
            processed = preprocess_image(roi)
            
            # SAVE IMAGE FOR DEBUGGING (First frame of every video only)
            if current_sec == 0:
                debug_name = f"{DEBUG_FOLDER}/{filename}_{name}.png"
                cv2.imwrite(debug_name, processed)
            
            # OCR with relaxed config (Let it read "PWR", "Ber", etc)
            config = "--psm 7" 
            text = pytesseract.image_to_string(processed, config=config)
            
            return extract_number_from_text(text, v_type)

        val_s = read_and_debug(S_coords, "S", "int")
        val_q = read_and_debug(Q_coords, "Q", "int")
        val_ber = read_and_debug(BER_coords, "BER", "ber")
        val_pwr = read_and_debug(PWR_coords, "PWR", "float")
        val_cn = read_and_debug(CN_coords, "CN", "float")

        results.append({
            "Filename": filename,
            "Timestamp": timestamp,
            "S": val_s,
            "Q": val_q,
            "BER": val_ber,
            "PWR": val_pwr,
            "CN": val_cn
        })
        
        current_sec += INTERVAL_SECONDS

    cap.release()
    return results

# --- MAIN LOOP ---
all_files = [f for f in os.listdir(VIDEO_FOLDER) if f.endswith(('.3gp', "wmv"))]
final_data = []

for idx, f in enumerate(all_files[0:1]):
    full_path = os.path.join(VIDEO_FOLDER, f)
    final_data.extend(process_video(full_path, f))

# Save
df = pd.DataFrame(final_data)
df.to_csv(OUTPUT_FILE, index=False)
print(f"Done. Check the '{DEBUG_FOLDER}' folder to see what the OCR saw!")