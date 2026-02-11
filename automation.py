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
INTERVAL_SECONDS = 30  # Extract data every 30 seconds

# POINT THIS TO YOUR INSTALLED TESSERACT EXE
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'



# S_coords = (np.int32(151), np.int32(67), np.int32(13), np.int32(12))
# Q_coords = (np.int32(150), np.int32(87), np.int32(14), np.int32(9))
# BER_coords = (np.int32(30), np.int32(102), np.int32(25), np.int32(11))
# PWR_coords = (np.int32(80), np.int32(104), np.int32(33), np.int32(7))
# CN_coords = (np.int32(131), np.int32(103), np.int32(29), np.int32(11))

# S_coords = (149, 68, 14, 10)
# Q_coords = (150, 86, 13, 11)
# BER_coords = (30, 103, 23, 9)
# PWR_coords = (79, 103, 31, 9)
# CN_coords = (131, 102, 26, 10)

#Working coordinates
# S_coords = (149, 65, 12, 13)
# Q_coords = (151, 86, 10, 11)
# PWR_coords = (80, 103, 7, 10)
# CN_coords = (132, 102, 14, 11)


S_coords = (149, 65, 12, 13)
Q_coords = (151, 86, 10, 11)
BER_coords = (13, 101, 42, 13)
PWR_coords = (80, 103, 7, 10)
CN_coords = (132, 102, 14, 11)
# ------------------------------------------------

def preprocess_image(img_crop):
    """
    Makes the text easier for the computer to read.
    Converts to grayscale, scales up, and applies thresholding.
    """
    gray = cv2.cvtColor(img_crop, cv2.COLOR_BGR2GRAY)
    # Resize to make text bigger (helps OCR)
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    # Apply thresholding (binarization) -> Text becomes black, background white
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return thresh

def parse_value(text, value_type):
    """
    Cleans up the messy text returned by OCR.
    """
    text = text.replace(" ", "").replace("O", "0").strip() # Common OCR errors
    
    try:
        if value_type == "int":
            # Extract only digits
            match = re.search(r'\d+', text)
            return int(match.group()) if match else None
        
        elif value_type == "float":
            # Extract float (looks for digits and dots)
            match = re.search(r'\d+\.?\d*', text)
            return float(match.group()) if match else None
            
        elif value_type == "sci":
            # Extract scientific notation (e.g., 1.0E-9)
            # Looks for numbers, E, -, and numbers
            match = re.search(r'[\d\.]+E-?\d+', text)
            return match.group() if match else None
            
    except:
        return None

def process_video(filepath, filename):
    results = []
    
    # 1. Parse Start Time from Filename
    # Format: 20140306-090003-599.3gp
    try:
        parts = filename.split('-')
        date_part = parts[0] # 20140306
        time_part = parts[1] # 090003
        ms_part = parts[2].split('.')[0] # 599
        
        start_dt = datetime.strptime(f"{date_part}{time_part}", "%Y%m%d%H%M%S")
        # Add milliseconds if needed
        start_dt += timedelta(milliseconds=int(ms_part))
    except Exception as e:
        print(f"Skipping {filename}: Could not parse date/time. Error: {e}")
        return []

    cap = cv2.VideoCapture(filepath)
    if not cap.isOpened():
        return []

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps
    
    print(f"Processing {filename} | Duration: {duration_sec/3600:.2f} hrs")

    # Loop through video at intervals
    current_sec = 0
    while current_sec < duration_sec:
        # Jump to specific time (in milliseconds)
        cap.set(cv2.CAP_PROP_POS_MSEC, current_sec * 1000)
        ret, frame = cap.read()
        
        if not ret:
            break
            
        # Calculate actual timestamp
        timestamp = start_dt + timedelta(seconds=current_sec)
        
        # --- EXTRACT DATA ---
        
        # Helper to crop and read
        def read_roi(coords, v_type, config="--psm 7"):
            x, y, w, h = coords
            roi = frame[y:y+h, x:x+w]
            processed = preprocess_image(roi)
            # psm 7 treats image as a single text line
            text = pytesseract.image_to_string(processed, config=config)
            return parse_value(text, v_type)

        # Extract S (Strength) - Integer
        val_s = read_roi(S_coords, "int")
        
        # Extract Q (Quality) - Integer
        val_q = read_roi(Q_coords, "int")
        
        # Extract BER - Scientific
        val_ber = read_roi(BER_coords, "sci")
        
        # Extract PWR - Float
        val_pwr = read_roi(PWR_coords, "float")
        
        # Extract CN - Float
        val_cn = read_roi(CN_coords, "float")

        # Append data
        row = {
            "Filename": filename,
            "Timestamp": timestamp,
            "Video_Time_Sec": current_sec,
            "S": val_s,
            "Q": val_q,
            "BER": val_ber,
            "PWR": val_pwr,
            "CN": val_cn
        }
        results.append(row)
        
        # Move to next interval
        current_sec += INTERVAL_SECONDS

    cap.release()
    return results

# --- MAIN EXECUTION ---
all_data = []
files = [f for f in os.listdir(VIDEO_FOLDER) if f.endswith(('.3gp', "wmv"))]

for i, f in enumerate(files[0:1]):
    print(f"[{i+1}/{len(files)}] analyzing {f}...")
    full_path = os.path.join(VIDEO_FOLDER, f)
    data = process_video(full_path, f)
    all_data.extend(data)

# Save to CSV
df = pd.DataFrame(all_data)
df.to_csv(OUTPUT_FILE, index=False)
print(f"Done! Saved {len(df)} rows to {OUTPUT_FILE}")