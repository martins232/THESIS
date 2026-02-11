import cv2
import pytesseract
import pandas as pd
import os
import re
from datetime import datetime, timedelta
import numpy as np

# ============================================================
# CONFIGURATION
# ============================================================
VIDEO_FOLDER = r"F:\New\JOS SIGNAL 2014 conv\1 FEB MAR 2014"
OUTPUT_FILE = "signal_analysis_results.csv"
INTERVAL_SECONDS = 30

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# -------- ROIs (from capture.py) --------
S_coords   = (150, 68, 12, 10)
Q_coords   = (150, 86, 11, 11)
BER_coords = (30, 102, 23, 10)
PWR_coords = (80, 103, 7, 10)
CN_coords  = (132, 103, 14, 11)

# -------- DEBUG --------
DEBUG_OCR = False
DEBUG_DIR = "ocr_debug"
if DEBUG_OCR and not os.path.exists(DEBUG_DIR):
    os.makedirs(DEBUG_DIR)

# ============================================================
# IMAGE PREPROCESSING
# ============================================================
def expand_roi(coords, pad=3, frame_shape=None):
    x, y, w, h = coords
    x = max(0, x - pad)
    y = max(0, y - pad)
    w = w + 2 * pad
    h = h + 2 * pad
    if frame_shape is not None:
        H, W = frame_shape[:2]
        w = min(w, W - x)
        h = min(h, H - y)
    return x, y, w, h

def preprocess_variants(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

    variants = []

    blur = cv2.GaussianBlur(gray, (3,3), 0)

    _, t1 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, t2 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    adapt = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2,2))
    open1 = cv2.morphologyEx(t1, cv2.MORPH_OPEN, kernel)
    open2 = cv2.morphologyEx(t2, cv2.MORPH_OPEN, kernel)

    variants.extend([t1, t2, adapt, cv2.bitwise_not(adapt), open1, open2])
    return variants

# ============================================================
# OCR + PARSING
# ============================================================
TESS_CONFIG = {
    "int":   "--psm 8 -c tessedit_char_whitelist=0123456789",
    "float": "--psm 8 -c tessedit_char_whitelist=0123456789.-",
    "sci":   "--psm 7 -c tessedit_char_whitelist=0123456789Ee+-."
}

def parse_value(text, vtype):
    if not text:
        return None

    text = text.replace(" ", "").replace(",", ".")
    text = re.sub(r'[Oo]', '0', text)
    text = re.sub(r'[lI]', '1', text)

    if vtype == "int":
        m = re.search(r'\d+', text)
        return int(m.group()) if m else None

    if vtype == "float":
        m = re.search(r'\d+\.?\d*', text)
        return float(m.group()) if m else None

    if vtype == "sci":
        m = re.search(r'\d+\.?\d*[Ee]-?\d+', text)
        return m.group() if m else None

    return None

def read_value(frame, coords, vtype, tag=""):
    x, y, w, h = expand_roi(coords, frame_shape=frame.shape)
    roi = frame[y:y+h, x:x+w]

    best_raw = None
    best_digits = 0

    for i, img in enumerate(preprocess_variants(roi)):
        raw = pytesseract.image_to_string(img, config=TESS_CONFIG[vtype])
        val = parse_value(raw, vtype)

        if DEBUG_OCR:
            cv2.imwrite(f"{DEBUG_DIR}/{tag}_{i}.png", img)
            with open(f"{DEBUG_DIR}/{tag}_{i}.txt", "w") as f:
                f.write(raw)

        if val is not None:
            return val, raw

        digits = len(re.findall(r'\d', raw))
        if digits > best_digits:
            best_digits = digits
            best_raw = raw

    return None, best_raw

# ============================================================
# VIDEO PROCESSING
# ============================================================
def parse_start_time(filename):
    try:
        date, time, ms = filename.split('-')
        ms = ms.split('.')[0]
        dt = datetime.strptime(date + time, "%Y%m%d%H%M%S")
        return dt + timedelta(milliseconds=int(ms))
    except:
        return None

def process_video(path, filename):
    start_time = parse_start_time(filename)
    if start_time is None:
        return []

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return []

    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frames / fps

    print(f"Processing {filename} ({duration/3600:.2f} hrs)")

    rows = []
    t = 0

    while t < duration:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ret, frame = cap.read()
        if not ret:
            break

        ts = start_time + timedelta(seconds=t)

        S, _   = read_value(frame, S_coords,   "int",   "S")
        Q, _   = read_value(frame, Q_coords,   "int",   "Q")
        BER, _ = read_value(frame, BER_coords, "sci",   "BER")
        PWR, _ = read_value(frame, PWR_coords, "float", "PWR")
        CN, _  = read_value(frame, CN_coords,  "float", "CN")

        rows.append({
            "Filename": filename,
            "Timestamp": ts,
            "Video_Time_Sec": t,
            "S": S,
            "Q": Q,
            "BER": BER,
            "PWR": PWR,
            "CN": CN
        })

        t += INTERVAL_SECONDS

    cap.release()
    return rows

# ============================================================
# MAIN
# ============================================================
all_rows = []

files = [f for f in os.listdir(VIDEO_FOLDER) if f.lower().endswith((".3gp", ".wmv"))]

for i, f in enumerate(files[0:1]):
    print(f"[{i+1}/{len(files)}] {f}")
    path = os.path.join(VIDEO_FOLDER, f)
    all_rows.extend(process_video(path, f))

df = pd.DataFrame(all_rows)
df.to_csv(OUTPUT_FILE, index=False)

print(f"\n✅ DONE — {len(df)} rows written to {OUTPUT_FILE}")
