import cv2
import pytesseract
import pandas as pd
import os
import re
from datetime import datetime, timedelta
import numpy as np

# --- CONFIGURATION ---
VIDEO_FOLDER = r"F:\New\JOS SIGNAL 2014 conv\1 FEB MAR 2014"
OUTPUT_FOLDER = "signal_results"  # Folder to save individual CSV files
MASTER_OUTPUT_FILE = "signal_analysis_master.csv"  # Combined results
INTERVAL_SECONDS = 30  # Extract data every 30 seconds

# POINT THIS TO YOUR INSTALLED TESSERACT EXE
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# --- ROI SELECTION MODE ---
# "per_video"  → opens ROI dialogue for EVERY video (your request)
# "once"       → select ROIs once, reuse for all videos
# "static"     → use the hardcoded fallback coords below (original behaviour)
ROI_MODE = "per_video"

# Fallback / default coordinates used when ROI selection is skipped or fails.
# These are also shown as a visual hint in the selection window title.
DEFAULT_S_coords   = (135, 65,  18, 14)
DEFAULT_Q_coords   = (135, 84,  18, 20)
DEFAULT_BER_coords = (16,  100, 43, 13)
DEFAULT_PWR_coords = (81,  100, 26, 13)
DEFAULT_CN_coords  = (125, 100, 26, 13)

# Zoom factor for the ROI selection window (makes small frames easier to click)
ROI_ZOOM = 1
# ------------------------------------------------


# ──────────────────────────────────────────────
# ROI SELECTION HELPERS
# ──────────────────────────────────────────────

def select_rois_for_video(filepath, filename):
    """
    Opens the first frame of `filepath` at ROI_ZOOM× zoom and asks the user
    to draw 5 boxes in order: S, Q, BER, PWR, CN.

    Returns a dict:
        {"S": (x,y,w,h), "Q": ..., "BER": ..., "PWR": ..., "CN": ...}
    or None if the user cancelled / selection failed.

    Instructions shown in the window title bar update as each box is drawn.
    """
    cap = cv2.VideoCapture(filepath)
    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        print(f"  ⚠️  Could not read first frame of {filename} for ROI selection.")
        return None

    h, w = frame.shape[:2]
    big = cv2.resize(frame, (w * ROI_ZOOM, h * ROI_ZOOM),
                     interpolation=cv2.INTER_NEAREST)

    roi_names  = ["S", "Q", "BER", "PWR", "CN"]
    roi_hints  = [
        "S value  (the number to the right of the S bar)",
        "Q value  (the number to the right of the Q bar)",
        "BER text (e.g. 'Ber:1.0E-9')",
        "PWR text (e.g. 'PWR:47dBuV'  — or just the number)",
        "CN text  (e.g. 'CN:12.0dB'  — or just the number)",
    ]

    print(f"\n  📐 ROI Selection for: {filename}")
    print(f"     Draw {len(roi_names)} boxes in order, pressing ENTER/SPACE after each.")
    print(f"     Press ESC at any point to cancel and use default coordinates.\n")

    coords = {}
    window_name = "ROI Selection  —  draw box then press ENTER/SPACE  |  ESC = cancel"

    for i, name in enumerate(roi_names):
        title = (f"[{i+1}/{len(roi_names)}]  Draw box around:  {roi_hints[i]}"
                 f"   |   Press ENTER/SPACE when done   |   ESC = cancel")
        cv2.setWindowTitle(window_name, title) if i > 0 else None

        # selectROI returns (x, y, w, h) on the ZOOMED image
        rect = cv2.selectROI(window_name, big,
                             showCrosshair=True, fromCenter=False)

        x_big, y_big, w_big, h_big = rect

        # User pressed ESC (returns all-zero rect)
        if w_big == 0 or h_big == 0:
            print(f"  ⚠️  Selection cancelled at '{name}'. Using default coordinates.")
            cv2.destroyWindow(window_name)
            return None

        # Scale back to original video pixel coords
        ox = max(0, int(x_big / ROI_ZOOM))
        oy = max(0, int(y_big / ROI_ZOOM))
        ow = max(1, int(w_big  / ROI_ZOOM))
        oh = max(1, int(h_big  / ROI_ZOOM))
        coords[name] = (ox, oy, ow, oh)
        print(f"     ✅  {name:>3}: ({ox}, {oy}, {ow}, {oh})")

    cv2.destroyWindow(window_name)

    print(f"\n  Selected coordinates (copy-paste if you want to make them static):")
    for n, c in coords.items():
        print(f"     {n}_coords = {c}")

    return coords


def get_coords(filepath, filename, shared_coords):
    """
    Returns the 5 coordinate tuples to use for this video, according to ROI_MODE.

    `shared_coords` is a mutable list[dict] used to cache the "once" selection.
    """
    if ROI_MODE == "static":
        return (DEFAULT_S_coords, DEFAULT_Q_coords,
                DEFAULT_BER_coords, DEFAULT_PWR_coords, DEFAULT_CN_coords)

    if ROI_MODE == "once":
        if not shared_coords:          # First video – prompt user
            result = select_rois_for_video(filepath, filename)
            if result is None:
                print("  ℹ️  Falling back to default coordinates for all videos.")
                result = {
                    "S":   DEFAULT_S_coords,
                    "Q":   DEFAULT_Q_coords,
                    "BER": DEFAULT_BER_coords,
                    "PWR": DEFAULT_PWR_coords,
                    "CN":  DEFAULT_CN_coords,
                }
            shared_coords.append(result)   # cache it
        c = shared_coords[0]
        return c["S"], c["Q"], c["BER"], c["PWR"], c["CN"]

    # ROI_MODE == "per_video" (default)
    result = select_rois_for_video(filepath, filename)
    if result is None:
        print("  ℹ️  Falling back to default coordinates for this video.")
        return (DEFAULT_S_coords, DEFAULT_Q_coords,
                DEFAULT_BER_coords, DEFAULT_PWR_coords, DEFAULT_CN_coords)
    return result["S"], result["Q"], result["BER"], result["PWR"], result["CN"]


# ──────────────────────────────────────────────
# IMAGE PREPROCESSING
# ──────────────────────────────────────────────

def preprocess_ber_image(img_crop):
    """Special preprocessing for BER field  ('Ber:1.0E-9' format)."""
    gray = cv2.cvtColor(img_crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
    filtered = cv2.bilateralFilter(gray, 9, 75, 75)

    thresh1 = cv2.adaptiveThreshold(
        filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 15, 3)
    _, thresh2 = cv2.threshold(filtered, 0, 255,
                               cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    combined = cv2.bitwise_or(thresh1, thresh2)

    k2 = np.ones((2, 2), np.uint8)
    k1 = np.ones((1, 1), np.uint8)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, k2)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN,  k1)
    combined = cv2.dilate(combined, k2, iterations=1)
    return combined


def preprocess_image(img_crop, mode='default'):
    """Standard preprocessing for S, Q, PWR, CN fields."""
    gray = cv2.cvtColor(img_crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
    denoised = cv2.fastNlMeansDenoising(gray, None, h=10,
                                        templateWindowSize=7,
                                        searchWindowSize=21)
    _, thresh = cv2.threshold(denoised, 0, 255,
                              cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = np.ones((2, 2), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, k)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN,  k)
    sharp  = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
    thresh = cv2.filter2D(thresh, -1, sharp)
    return thresh


# ──────────────────────────────────────────────
# VALUE PARSERS  (unchanged from original)
# ──────────────────────────────────────────────

def parse_ber_value(text):
    text = text.strip().upper()
    text = (text.replace(" ","").replace("O","0").replace("o","0")
                .replace("l","1").replace("I","1").replace("|","1")
                .replace("S","5").replace("Z","2"))
    text = re.sub(r'^[Bb][Ee][Rr]:?', '', text)

    m = re.search(r'(\d+\.?\d*)[Ee][-+]?(\d+)', text)
    if m:
        sign = '-' if '-' in text[m.start():m.end()+2] else ''
        return f"{m.group(1)}E{sign}{m.group(2)}"

    m = re.search(r'(\d+\.?\d*)[-](\d+)', text)
    if m:
        return f"{m.group(1)}E-{m.group(2)}"

    m = re.search(r'(\d+\.?\d*)[0B8][-]?(\d+)', text)
    if m:
        return f"{m.group(1)}E-{m.group(2)}"

    return None


def parse_value(text, value_type):
    text = (text.strip().replace(" ","").replace("O","0").replace("o","0")
                .replace("l","1").replace("I","1").replace("|","1")
                .replace("S","5").replace("Z","2").replace("B","8").replace("G","6"))
    try:
        if value_type == "int":
            m = re.search(r'\d+', text)
            if m:
                val = int(m.group())
                return None if val > 100 else val
        elif value_type == "float":
            m = re.search(r'-?\d+\.?\d*', text)
            if m:
                val = float(m.group())
                return None if abs(val) > 200 else val
    except Exception as e:
        print(f"Parse error for '{text}' as {value_type}: {e}")
    return None


# ──────────────────────────────────────────────
# VIDEO PROCESSOR  (unchanged logic, coords injected)
# ──────────────────────────────────────────────

def process_video(filepath, filename, S_coords, Q_coords,
                  BER_coords, PWR_coords, CN_coords):
    results = []

    try:
        parts     = filename.split('-')
        date_part = parts[0]
        time_part = parts[1]
        ms_part   = parts[2].split('.')[0]
        start_dt  = datetime.strptime(f"{date_part}{time_part}", "%Y%m%d%H%M%S")
        start_dt += timedelta(milliseconds=int(ms_part))
    except Exception as e:
        print(f"Skipping {filename}: Could not parse date/time. Error: {e}")
        return []

    cap = cv2.VideoCapture(filepath)
    if not cap.isOpened():
        print(f"Could not open video: {filename}")
        return []

    fps          = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps == 0:
        print(f"Invalid FPS for {filename}")
        cap.release()
        return []

    duration_sec = total_frames / fps
    print(f"Processing {filename} | Duration: {duration_sec/60:.2f} mins | FPS: {fps:.2f}")

    current_sec = 0
    frame_count = 0

    while current_sec < duration_sec:
        cap.set(cv2.CAP_PROP_POS_MSEC, current_sec * 1000)
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        timestamp = start_dt + timedelta(seconds=current_sec)

        def read_roi(coords, v_type,
                     config="--psm 7 -c tessedit_char_whitelist=0123456789.E-"):
            x, y, w, h = coords
            x = max(0, x - 2);  y = max(0, y - 2)
            w = w + 4;           h = h + 4
            roi       = frame[y:y+h, x:x+w]
            processed = preprocess_image(roi)
            if frame_count <= 5:
                cv2.imwrite(f"debug_{v_type}_{frame_count}.png", processed)
            text = pytesseract.image_to_string(processed, config=config)
            if frame_count <= 5 and v_type in ['int', 'float']:
                print(f"  {v_type} OCR raw: '{text.strip()}'")
            return parse_value(text, v_type)

        def read_ber_roi(coords):
            x, y, w, h = coords
            x = max(0, x - 2);  y = max(0, y - 2)
            w = w + 4;           h = h + 4
            roi       = frame[y:y+h, x:x+w]
            processed = preprocess_ber_image(roi)
            if frame_count <= 5:
                cv2.imwrite(f"debug_BER_enhanced_{frame_count}.png", processed)
                cv2.imwrite(f"debug_BER_original_{frame_count}.png", roi)
            config = "--psm 7 -c tessedit_char_whitelist=BERber:0123456789.E-"
            text   = pytesseract.image_to_string(processed, config=config)
            if frame_count <= 5:
                print(f"  BER OCR raw text: '{text.strip()}'")
            return parse_ber_value(text)

        val_s   = read_roi(S_coords,   "int",   config="--psm 10 -c tessedit_char_whitelist=0123456789")
        val_q   = read_roi(Q_coords,   "int",   config="--psm 10 -c tessedit_char_whitelist=0123456789")
        val_ber = read_ber_roi(BER_coords)
        val_pwr = read_roi(PWR_coords, "float", config="--psm 7 -c tessedit_char_whitelist=0123456789.-")
        val_cn  = read_roi(CN_coords,  "float", config="--psm 10 -c tessedit_char_whitelist=0123456789.d")

        results.append({
            "Filename":      filename,
            "Timestamp":     timestamp.strftime("%d/%m/%Y %H:%M:%S"),
            "Video_Time_Sec": current_sec,
            "S":   val_s,
            "Q":   val_q,
            "BER": val_ber,
            "PWR": val_pwr,
            "CN":  val_cn,
        })

        if frame_count % 10 == 0:
            print(f"  Processed {frame_count} frames ({current_sec/60:.1f} mins)...")

        current_sec += INTERVAL_SECONDS

    cap.release()
    print(f"  Extracted {len(results)} data points from {filename}")
    return results


# ──────────────────────────────────────────────
# MAIN EXECUTION
# ──────────────────────────────────────────────

if not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER)
    print(f"Created output folder: {OUTPUT_FOLDER}")

all_data = []
files    = sorted([f for f in os.listdir(VIDEO_FOLDER)
                   if f.endswith(('.3gp', '.wmv', '.mp4', '.avi'))])

processed_files = set()
if os.path.exists(OUTPUT_FOLDER):
    processed_files = {f.replace('.csv', '')
                       for f in os.listdir(OUTPUT_FOLDER)
                       if f.endswith('.csv')}

print("="*70)
print("VIDEO PROCESSING STARTED")
print("="*70)
print(f"Found {len(files)} video files")
print(f"Already processed: {len(processed_files)} files")
print(f"Remaining to process: {len(files) - len(processed_files)} files")
print(f"ROI mode: {ROI_MODE}")
print("="*70)

total_processed = 0
total_failed    = 0
total_skipped   = len(processed_files)
failed_videos   = []
shared_coords   = []   # used only when ROI_MODE == "once"

for i, f in enumerate(files):
    video_name = os.path.splitext(f)[0]
    full_path  = os.path.join(VIDEO_FOLDER, f)

    # ── Skip already-processed videos ────────────────────────────────────
    if video_name in processed_files:
        print(f"\n[{i+1}/{len(files)}] ⏭️  Skipping {f} (already processed)")
        existing_csv = os.path.join(OUTPUT_FOLDER, f"{video_name}.csv")
        if os.path.exists(existing_csv):
            try:
                existing_df = pd.read_csv(existing_csv)
                all_data.extend(existing_df.to_dict('records'))
            except Exception as e:
                print(f"  ⚠️  Error loading existing CSV: {e}")
        continue

    print(f"\n[{i+1}/{len(files)}] 🎬 Analyzing {f}...")

    # ── ROI selection ─────────────────────────────────────────────────────
    S_c, Q_c, BER_c, PWR_c, CN_c = get_coords(full_path, f, shared_coords)

    try:
        data = process_video(full_path, f, S_c, Q_c, BER_c, PWR_c, CN_c)

        if data:
            video_df = pd.DataFrame(data)
            print(f"  🧹 Cleaning data for {f}...")

            video_df['S'] = video_df['S'].ffill()
            video_df['Q'] = video_df['Q'].ffill()

            cn_outliers = video_df['CN'] > 50
            if cn_outliers.sum() > 0:
                print(f"  Found {cn_outliers.sum()} CN outliers in {f}")
                for idx in video_df[cn_outliers].index:
                    original = video_df.loc[idx, 'CN']
                    if pd.notna(original):
                        str_val = str(int(original))
                        if len(str_val) >= 3:
                            corrected = float(str_val[-2:])
                            video_df.loc[idx, 'CN'] = corrected
                            print(f"    Corrected CN: {original} -> {corrected}")
                        elif 50 < original < 80:
                            print(f"    Warning: CN={original} at idx {idx} — keeping as is")

            video_df = video_df.ffill().bfill()

            output_csv = os.path.join(OUTPUT_FOLDER, f"{video_name}.csv")
            video_df.to_csv(output_csv, index=False)
            print(f"  ✅ Saved {len(video_df)} rows to {output_csv}")

            all_data.extend(video_df.to_dict('records'))
            total_processed += 1
        else:
            print(f"  ⚠️  No data extracted from {f}")
            total_failed += 1
            failed_videos.append((f, "No data extracted"))

    except KeyboardInterrupt:
        print("\n\n⚠️  Process interrupted by user!")
        print(f"Progress: {total_processed} processed, {total_failed} failed, "
              f"{total_skipped} skipped")
        print("You can resume later — already processed files will be skipped.")
        break
    except Exception as e:
        print(f"  ❌ Error processing {f}: {e}")
        import traceback
        traceback.print_exc()
        total_failed += 1
        failed_videos.append((f, str(e)))
        continue


# ── Master file ───────────────────────────────────────────────────────────
print("\n" + "="*70)
print("CREATING MASTER FILE")
print("="*70)

if all_data:
    df = pd.DataFrame(all_data)
    df.to_csv(MASTER_OUTPUT_FILE, index=False)
    print(f"\n✅ Saved master file with {len(df)} total rows to {MASTER_OUTPUT_FILE}")

    print("\n" + "="*70)
    print("FINAL SUMMARY STATISTICS")
    print("="*70)
    print(f"Total records:              {len(df):,}")
    print(f"Unique videos:              {df['Filename'].nunique()}")
    print(f"Successfully processed:     {total_processed} videos")
    print(f"Failed:                     {total_failed} videos")
    print(f"Skipped (already done):     {total_skipped} videos")

    print(f"\nMissing values per column:")
    missing = df.isnull().sum()
    print("  ✅ No missing values!" if missing.sum() == 0 else missing)

    print(f"\nValue ranges:")
    print(f"  S:   {df['S'].min():>6.0f} - {df['S'].max():<6.0f}")
    print(f"  Q:   {df['Q'].min():>6.0f} - {df['Q'].max():<6.0f}")
    print(f"  PWR: {df['PWR'].min():>6.1f} - {df['PWR'].max():<6.1f}")
    print(f"  CN:  {df['CN'].min():>6.1f} - {df['CN'].max():<6.1f}")

    print(f"\nBER values distribution:")
    for ber_val, count in df['BER'].value_counts().head(5).items():
        print(f"  {ber_val}: {count:,} occurrences ({count/len(df)*100:.1f}%)")

    print(f"\nTop 10 videos by record count:")
    for filename, count in df['Filename'].value_counts().head(10).items():
        print(f"  {filename}: {count:,} records")

    print(f"\n✅ Individual CSV files saved in folder: {OUTPUT_FOLDER}/")

    if failed_videos:
        print(f"\n⚠️  Failed videos ({len(failed_videos)}):")
        failed_log = os.path.join(OUTPUT_FOLDER, "failed_videos.txt")
        with open(failed_log, 'w') as fh:
            for video, error in failed_videos:
                print(f"  - {video}: {error}")
                fh.write(f"{video}: {error}\n")
        print(f"  Failed videos log saved to: {failed_log}")

    print("="*70)
else:
    print("\n❌ No data extracted!")
    if failed_videos:
        print(f"\nFailed videos ({len(failed_videos)}):")
        for video, error in failed_videos:
            print(f"  - {video}: {error}")
    print("="*70)