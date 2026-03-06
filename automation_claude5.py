#automation_claude3.py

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

# Global ROI coordinates — will be set interactively if not overridden.
# You can still hard-code these to skip the prompt for every video:
#   S_coords = (149, 65, 12, 13)  etc.
# Leave as None to always prompt.
S_coords   = None
Q_coords   = None
BER_coords = None
PWR_coords = None
CN_coords  = None

ROI_NAMES  = ["S_coords", "Q_coords", "BER_coords", "PWR_coords", "CN_coords"]
SCALE_FACTOR = 2  # Zoom factor for the ROI-selection window

# ── ROI selection instructions shown to the user ─────────────────────────────
ROI_INSTRUCTIONS = {
    "S_coords":   "number only  (e.g. the '41' on the right of the S bar)",
    "Q_coords":   "number only  (e.g. the '70' on the right of the Q bar)",
    "BER_coords": "full label   (e.g. 'Ber:1.0E-9')",
    "PWR_coords": "full label   (e.g. 'PWR:47dBuV')",
    "CN_coords":  "full label   (e.g. 'CN:12.0dB')",
}
# ------------------------------------------------


def select_rois_for_video(filepath, filename):
    """
    Opens the first frame of *filepath* in a zoomed window and asks the user
    to draw exactly 5 ROI boxes (S, Q, BER, PWR, CN — in that order).
    Returns a tuple: (S_coords, Q_coords, BER_coords, PWR_coords, CN_coords)
    where each coord is (x, y, w, h) in the *original* (unscaled) resolution.
    Returns None if the frame cannot be read or fewer than 5 boxes are drawn.
    """
    cap = cv2.VideoCapture(filepath)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        print(f"  ❌ Could not read first frame of {filename} for ROI selection.")
        return None

    height, width = frame.shape[:2]
    big_frame = cv2.resize(
        frame,
        (width * SCALE_FACTOR, height * SCALE_FACTOR),
        interpolation=cv2.INTER_NEAREST,
    )

    window_title = f"ROI Selection — {filename}  ({SCALE_FACTOR}x zoom)"

    print("\n" + "="*70)
    print(f"  ROI SELECTION FOR: {filename}")
    print("="*70)
    print(f"  A {SCALE_FACTOR}x-zoomed preview window will open.")
    print("  Draw each box, then press  ENTER  or  SPACE  to confirm it.")
    print("  You must draw exactly 5 boxes in this order:")
    for idx, name in enumerate(ROI_NAMES, 1):
        instruction = ROI_INSTRUCTIONS.get(name, "")
        print(f"    {idx}. {name.replace('_coords', ''):<6}  →  {instruction}")
    print("  Press  ESC  after the 5th box to close the window.")
    print("="*70 + "\n")

    rois_big = cv2.selectROIs(
        window_title,
        big_frame,
        showCrosshair=True,
        fromCenter=False,
    )
    cv2.destroyAllWindows()

    if len(rois_big) < 5:
        print(f"  ⚠️  Only {len(rois_big)} box(es) drawn — need 5. Skipping video.")
        return None

    coords = []
    print("\n  --- Detected ROI coordinates (original resolution) ---")
    for i, rect in enumerate(rois_big[:5]):
        x_big, y_big, w_big, h_big = rect
        x = int(x_big / SCALE_FACTOR)
        y = int(y_big / SCALE_FACTOR)
        w = int(w_big / SCALE_FACTOR)
        h = int(h_big / SCALE_FACTOR)
        print(f"  {ROI_NAMES[i]} = ({x}, {y}, {w}, {h})")
        coords.append((x, y, w, h))

    print()
    return tuple(coords)


# ── image-processing helpers ─────────────────────────────────────────────────

def preprocess_ber_image(img_crop):
    """Special preprocessing for BER field with 'Ber:1.0E-9' format."""
    gray = cv2.cvtColor(img_crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
    filtered = cv2.bilateralFilter(gray, 9, 75, 75)

    thresh1 = cv2.adaptiveThreshold(
        filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 15, 3,
    )
    _, thresh2 = cv2.threshold(
        filtered, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    combined = cv2.bitwise_or(thresh1, thresh2)

    kernel_close  = np.ones((2, 2), np.uint8)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel_close)
    kernel_open   = np.ones((1, 1), np.uint8)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN,  kernel_open)
    kernel_dilate = np.ones((2, 2), np.uint8)
    combined = cv2.dilate(combined, kernel_dilate, iterations=1)

    return combined


def preprocess_image(img_crop, mode="default"):
    """Enhanced preprocessing with multiple strategies for different text types."""
    gray = cv2.cvtColor(img_crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
    denoised = cv2.fastNlMeansDenoising(
        gray, None, h=10, templateWindowSize=7, searchWindowSize=21
    )
    _, thresh = cv2.threshold(
        denoised, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    kernel = np.ones((2, 2), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN,  kernel)

    kernel_sharpen = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
    thresh = cv2.filter2D(thresh, -1, kernel_sharpen)

    return thresh


# ── value parsers ────────────────────────────────────────────────────────────

def parse_ber_value(text):
    """Parse BER from full-label crop like 'Ber:1.0E-9' → '1.0E-9'.

    FIX: If the OCR drops the decimal point and returns a mantissa >= 10
    (e.g. '10E-9' instead of '1.0E-9'), we reinsert it:
        10  → 1.0
        15  → 1.5
        25  → 2.5
    This covers the common Satlink display values like 1.0E-9, 1.5E-7, etc.
    """
    text = (
        text.strip()
            .upper()
            .replace(" ", "")
            .replace("O", "0").replace("o", "0")
            .replace("l", "1").replace("I", "1").replace("|", "1")
            .replace("S", "5").replace("Z", "2")
    )
    # Strip leading label
    text = re.sub(r'^[Bb][Ee][Rr]:?', '', text)

    match = re.search(r'(\d+\.?\d*)[Ee][-+]?(\d+)', text)
    if match:
        mantissa_str = match.group(1)
        exponent_str = match.group(2)
        sign = '-' if '-' in text[match.start():match.end() + 2] else ''

        # ── FIX 1: reinsert dropped decimal point in mantissa ────────────────
        # If mantissa has no dot and its integer value is >= 10, the dot
        # was dropped by OCR (e.g. '10' should be '1.0', '15' → '1.5')
        if '.' not in mantissa_str:
            mantissa_val = int(mantissa_str)
            if mantissa_val >= 10:
                # Insert dot after first digit: 10 → 1.0, 25 → 2.5
                mantissa_str = mantissa_str[0] + '.' + mantissa_str[1:]

        return f"{mantissa_str}E{sign}{exponent_str}"

    match = re.search(r'(\d+\.?\d*)[-](\d+)', text)
    if match:
        return f"{match.group(1)}E-{match.group(2)}"

    match = re.search(r'(\d+\.?\d*)[0B8][-]?(\d+)', text)
    if match:
        return f"{match.group(1)}E-{match.group(2)}"

    return None


def parse_pwr_value(text):
    """Parse PWR from full-label crop like 'PWR:47dBuV' → 47.0.

    FIX: PWR in dBuV is always positive on this equipment.
    Any negative result is an OCR artefact — take abs().
    """
    text = (
        text.strip()
            .replace(" ", "")
            .replace("O", "0").replace("o", "0")
            .replace("l", "1").replace("I", "1").replace("|", "1")
            .replace("Z", "2").replace("G", "6")
    )

    # Strip leading label  PWR: / Pwr: / pwr:
    text = re.sub(r'^[Pp][Ww][Rr]:?', '', text)

    match = re.search(r'-?\d+\.?\d*', text)
    if match:
        val = float(match.group())
        if abs(val) > 200:
            return None
        # ── FIX 2: PWR is always positive — abs() removes spurious minus ────
        return abs(val)
    return None


def parse_cn_value(text):
    """Parse CN from full-label crop like 'CN:12.0dB' → 12.0.

    FIX: The 'dB' suffix bleeds into the number when OCR misreads 'd' as
    a digit, producing values like 12.04, 12.068, 12.008.
    We round to 1 decimal place and clamp to the valid range 0–30 dB.
    """
    text = (
        text.strip()
            .replace(" ", "")
            .replace("O", "0").replace("o", "0")
            .replace("l", "1").replace("I", "1").replace("|", "1")
            .replace("Z", "2").replace("G", "6")
    )

    # Strip leading label  CN: / Cn: / cn:
    text = re.sub(r'^[Cc][Nn]:?', '', text)

    # Strip any trailing non-numeric suffix (dB, dBuV, B, etc.) before parsing
    # Keep only digits, dot, and leading minus
    text = re.sub(r'[a-zA-Z]+.*$', '', text)

    match = re.search(r'-?\d+\.?\d*', text)
    if match:
        val = float(match.group())
        # ── FIX 3: clamp to valid CN range and round to 1 dp ────────────────
        if val < 0 or val > 30:
            return None
        return round(val, 1)
    return None


def parse_value(text, value_type):
    """Generic parser for plain-number fields (S and Q)."""
    text = (
        text.strip()
            .replace(" ", "")
            .replace("O", "0").replace("o", "0")
            .replace("l", "1").replace("I", "1").replace("|", "1")
            .replace("S", "5").replace("Z", "2")
            .replace("B", "8").replace("G", "6")
    )
    try:
        if value_type == "int":
            match = re.search(r'\d+', text)
            if match:
                val = int(match.group())
                return None if val > 100 else val
            return None

        elif value_type == "float":
            match = re.search(r'-?\d+\.?\d*', text)
            if match:
                val = float(match.group())
                return None if abs(val) > 200 else val
            return None

    except Exception as e:
        print(f"Parse error for '{text}' as {value_type}: {e}")
        return None


# ── main video processor ─────────────────────────────────────────────────────

def process_video(filepath, filename, roi_coords):
    """
    Extract signal-quality data from *filepath*.

    ROI drawing guide
    -----------------
    S   → number only      (e.g. '41')
    Q   → number only      (e.g. '70')
    BER → full label+value (e.g. 'Ber:1.0E-9')
    PWR → full label+value (e.g. 'PWR:47dBuV')
    CN  → full label+value (e.g. 'CN:12.0dB')
    """
    s_c, q_c, ber_c, pwr_c, cn_c = roi_coords
    results = []

    # ── parse start timestamp from filename ──────────────────────────────────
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

        # ── ROI reader helpers ────────────────────────────────────────────────

        def read_roi(coords, v_type, config="--psm 7 -c tessedit_char_whitelist=0123456789.E-"):
            """Read a plain-number ROI (used for S and Q)."""
            x, y, w, h = coords
            x, y, w, h = max(0, x - 2), max(0, y - 2), w + 4, h + 4
            roi       = frame[y:y + h, x:x + w]
            processed = preprocess_image(roi)

            if frame_count <= 5:
                cv2.imwrite(f"debug_{v_type}_{frame_count}.png", processed)

            text = pytesseract.image_to_string(processed, config=config)

            if frame_count <= 5:
                print(f"  {v_type} OCR raw: '{text.strip()}'")

            return parse_value(text, v_type)

        def read_ber_roi(coords):
            """Read BER from a full-label crop like 'Ber:1.0E-9'."""
            x, y, w, h = coords
            x, y, w, h = max(0, x - 2), max(0, y - 2), w + 4, h + 4
            roi       = frame[y:y + h, x:x + w]
            processed = preprocess_ber_image(roi)

            if frame_count <= 5:
                cv2.imwrite(f"debug_BER_enhanced_{frame_count}.png", processed)
                cv2.imwrite(f"debug_BER_original_{frame_count}.png", roi)

            config = "--psm 7 -c tessedit_char_whitelist=BERber:0123456789.E-"
            text   = pytesseract.image_to_string(processed, config=config)

            if frame_count <= 5:
                print(f"  BER OCR raw text: '{text.strip()}'")

            return parse_ber_value(text)

        def read_pwr_roi(coords):
            """Read PWR from a full-label crop like 'PWR:47dBuV'."""
            x, y, w, h = coords
            x, y, w, h = max(0, x - 2), max(0, y - 2), w + 4, h + 4
            roi       = frame[y:y + h, x:x + w]
            processed = preprocess_image(roi)

            if frame_count <= 5:
                cv2.imwrite(f"debug_PWR_enhanced_{frame_count}.png", processed)
                cv2.imwrite(f"debug_PWR_original_{frame_count}.png", roi)

            config = "--psm 7 -c tessedit_char_whitelist=PWRpwr:0123456789.-dBuV"
            text   = pytesseract.image_to_string(processed, config=config)

            if frame_count <= 5:
                print(f"  PWR OCR raw text: '{text.strip()}'")

            return parse_pwr_value(text)

        def read_cn_roi(coords):
            """Read CN from a full-label crop like 'CN:12.0dB'."""
            x, y, w, h = coords
            x, y, w, h = max(0, x - 2), max(0, y - 2), w + 4, h + 4
            roi       = frame[y:y + h, x:x + w]
            processed = preprocess_image(roi)

            if frame_count <= 5:
                cv2.imwrite(f"debug_CN_enhanced_{frame_count}.png", processed)
                cv2.imwrite(f"debug_CN_original_{frame_count}.png", roi)

            config = "--psm 7 -c tessedit_char_whitelist=CNcn:0123456789.-dB"
            text   = pytesseract.image_to_string(processed, config=config)

            if frame_count <= 5:
                print(f"  CN OCR raw text: '{text.strip()}'")

            return parse_cn_value(text)

        # ── read each field ───────────────────────────────────────────────────
        val_s   = read_roi(s_c,  "int",   config="--psm 10 -c tessedit_char_whitelist=0123456789")
        val_q   = read_roi(q_c,  "int",   config="--psm 10 -c tessedit_char_whitelist=0123456789")
        val_ber = read_ber_roi(ber_c)
        val_pwr = read_pwr_roi(pwr_c)
        val_cn  = read_cn_roi(cn_c)

        row = {
            "Filename":       filename,
            "Timestamp":      timestamp.strftime("%d/%m/%Y %H:%M:%S"),
            "Video_Time_Sec": current_sec,
            "S":              val_s,
            "Q":              val_q,
            "BER":            val_ber,
            "PWR":            val_pwr,
            "CN":             val_cn,
        }
        results.append(row)

        if frame_count % 10 == 0:
            print(f"  Processed {frame_count} frames ({current_sec/60:.1f} mins)...")

        current_sec += INTERVAL_SECONDS

    cap.release()
    print(f"  Extracted {len(results)} data points from {filename}")
    return results


# ── MAIN EXECUTION ────────────────────────────────────────────────────────────

if not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER)
    print(f"Created output folder: {OUTPUT_FOLDER}")

all_data = []
files    = sorted(
    f for f in os.listdir(VIDEO_FOLDER)
    if f.lower().endswith(('.3gp', '.wmv', '.mp4', '.avi'))
)

processed_files = set()
if os.path.exists(OUTPUT_FOLDER):
    processed_files = {
        f.replace('.csv', '')
        for f in os.listdir(OUTPUT_FOLDER)
        if f.endswith('.csv')
    }

print("=" * 70)
print("VIDEO PROCESSING STARTED")
print("=" * 70)
print(f"Found {len(files)} video files")
print(f"Already processed: {len(processed_files)} files")
print(f"Remaining to process: {len(files) - len(processed_files)} files")
print("=" * 70)

total_processed = 0
total_failed    = 0
total_skipped   = len(processed_files)
failed_videos   = []

# ── determine whether global coords are pre-configured ───────────────────────
_global_coords_set = all(
    c is not None for c in [S_coords, Q_coords, BER_coords, PWR_coords, CN_coords]
)

for i, f in enumerate(files):
    video_name = os.path.splitext(f)[0]

    # ── skip already-processed videos ────────────────────────────────────────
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
    full_path = os.path.join(VIDEO_FOLDER, f)

    # ── resolve ROI coordinates for this video ───────────────────────────────
    if _global_coords_set:
        roi_coords = (S_coords, Q_coords, BER_coords, PWR_coords, CN_coords)
    else:
        roi_coords = select_rois_for_video(full_path, f)
        if roi_coords is None:
            print(f"  ❌ ROI selection failed for {f} — skipping.")
            total_failed += 1
            failed_videos.append((f, "ROI selection failed or incomplete"))
            continue

    # ── process the video ────────────────────────────────────────────────────
    try:
        data = process_video(full_path, f, roi_coords)

        if data:
            video_df = pd.DataFrame(data)

            print(f"  🧹 Cleaning data for {f}...")

            # Forward-fill S and Q (bar values don't jump unexpectedly)
            video_df['S'] = video_df['S'].ffill()
            video_df['Q'] = video_df['Q'].ffill()

            # PWR and CN are now clean from the parser — just ffill any NaNs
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
        print(f"Progress: {total_processed} processed, {total_failed} failed, {total_skipped} skipped")
        print("You can resume later — already processed files will be skipped.")
        break
    except Exception as e:
        print(f"  ❌ Error processing {f}: {e}")
        import traceback
        traceback.print_exc()
        total_failed += 1
        failed_videos.append((f, str(e)))
        continue


# ── MASTER FILE ───────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("CREATING MASTER FILE")
print("=" * 70)

if all_data:
    df = pd.DataFrame(all_data)
    df.to_csv(MASTER_OUTPUT_FILE, index=False)
    print(f"\n✅ Saved master file with {len(df)} total rows to {MASTER_OUTPUT_FILE}")

    print("\n" + "=" * 70)
    print("FINAL SUMMARY STATISTICS")
    print("=" * 70)
    print(f"Total records:              {len(df):,}")
    print(f"Unique videos:              {df['Filename'].nunique()}")
    print(f"Successfully processed:     {total_processed} videos")
    print(f"Failed:                     {total_failed} videos")
    print(f"Skipped (already done):     {total_skipped} videos")

    print(f"\nMissing values per column:")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("  ✅ No missing values!")
    else:
        print(missing)

    print(f"\nValue ranges:")
    print(f"  S:   {df['S'].min():>6.0f} - {df['S'].max():<6.0f}")
    print(f"  Q:   {df['Q'].min():>6.0f} - {df['Q'].max():<6.0f}")
    print(f"  PWR: {df['PWR'].min():>6.1f} - {df['PWR'].max():<6.1f}")
    print(f"  CN:  {df['CN'].min():>6.1f} - {df['CN'].max():<6.1f}")

    print(f"\nBER values distribution:")
    ber_counts = df['BER'].value_counts()
    for ber_val, count in ber_counts.head(5).items():
        print(f"  {ber_val}: {count:,} occurrences ({count/len(df)*100:.1f}%)")

    print(f"\nTop 10 videos by record count:")
    for filename, count in df['Filename'].value_counts().head(10).items():
        print(f"  {filename}: {count:,} records")

    print(f"\n✅ Individual CSV files saved in folder: {OUTPUT_FOLDER}/")

    if failed_videos:
        print(f"\n⚠️  Failed videos ({len(failed_videos)}):")
        failed_log = os.path.join(OUTPUT_FOLDER, "failed_videos.txt")
        with open(failed_log, 'w') as log_f:
            for video, error in failed_videos:
                print(f"  - {video}: {error}")
                log_f.write(f"{video}: {error}\n")
        print(f"  Failed videos log saved to: {failed_log}")

    print("=" * 70)

else:
    print("\n❌ No data extracted!")
    if failed_videos:
        print(f"\nFailed videos ({len(failed_videos)}):")
        for video, error in failed_videos:
            print(f"  - {video}: {error}")
    print("=" * 70)