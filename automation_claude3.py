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

# Coordinates from your ROI selection
S_coords = (149, 65, 12, 13)
Q_coords = (151, 86, 10, 11)
BER_coords = (13, 101, 42, 13)
PWR_coords = (80, 103, 7, 10)
CN_coords = (132, 102, 14, 11)
# ------------------------------------------------

def preprocess_ber_image(img_crop):
    """
    Special preprocessing specifically for BER field with "Ber:1.0E-9" format.
    Uses color-based segmentation instead of simple thresholding.
    """
    gray = cv2.cvtColor(img_crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
    filtered = cv2.bilateralFilter(gray, 9, 75, 75)
    
    thresh1 = cv2.adaptiveThreshold(
        filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY_INV, 15, 3
    )
    
    _, thresh2 = cv2.threshold(filtered, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    combined = cv2.bitwise_or(thresh1, thresh2)
    
    kernel_close = np.ones((2, 2), np.uint8)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel_close)
    
    kernel_open = np.ones((1, 1), np.uint8)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel_open)
    
    kernel_dilate = np.ones((2, 2), np.uint8)
    combined = cv2.dilate(combined, kernel_dilate, iterations=1)
    
    return combined

def preprocess_image(img_crop, mode='default'):
    """
    Enhanced preprocessing with multiple strategies for different text types.
    """
    gray = cv2.cvtColor(img_crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
    denoised = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
    
    _, thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    kernel = np.ones((2, 2), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    
    kernel_sharpen = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
    thresh = cv2.filter2D(thresh, -1, kernel_sharpen)
    
    return thresh

def parse_ber_value(text):
    """
    Specialized parser for BER field that extracts scientific notation.
    """
    text = text.strip().upper()
    text = text.replace(" ", "").replace("O", "0").replace("o", "0")
    text = text.replace("l", "1").replace("I", "1").replace("|", "1")
    text = text.replace("S", "5").replace("Z", "2")
    
    text = re.sub(r'^[Bb][Ee][Rr]:?', '', text)
    
    match = re.search(r'(\d+\.?\d*)[Ee][-+]?(\d+)', text)
    if match:
        mantissa = match.group(1)
        exponent = match.group(2)
        sign = '-' if '-' in text[match.start():match.end()+2] else ''
        return f"{mantissa}E{sign}{exponent}"
    
    match = re.search(r'(\d+\.?\d*)[-](\d+)', text)
    if match:
        return f"{match.group(1)}E-{match.group(2)}"
    
    match = re.search(r'(\d+\.?\d*)[0B8][-]?(\d+)', text)
    if match:
        return f"{match.group(1)}E-{match.group(2)}"
    
    return None

def parse_value(text, value_type):
    """
    Enhanced parsing with better error correction.
    """
    text = text.strip().replace(" ", "").replace("O", "0").replace("o", "0")
    text = text.replace("l", "1").replace("I", "1").replace("|", "1")
    text = text.replace("S", "5").replace("Z", "2").replace("B", "8").replace("G", "6")
    
    try:
        if value_type == "int":
            match = re.search(r'\d+', text)
            if match:
                val = int(match.group())
                if val > 100:
                    return None
                return val
            return None
        
        elif value_type == "float":
            match = re.search(r'-?\d+\.?\d*', text)
            if match:
                val = float(match.group())
                if abs(val) > 200:
                    return None
                return val
            return None
            
    except Exception as e:
        print(f"Parse error for '{text}' as {value_type}: {e}")
        return None

def process_video(filepath, filename):
    results = []
    
    try:
        parts = filename.split('-')
        date_part = parts[0]
        time_part = parts[1]
        ms_part = parts[2].split('.')[0]
        
        start_dt = datetime.strptime(f"{date_part}{time_part}", "%Y%m%d%H%M%S")
        start_dt += timedelta(milliseconds=int(ms_part))
    except Exception as e:
        print(f"Skipping {filename}: Could not parse date/time. Error: {e}")
        return []

    cap = cv2.VideoCapture(filepath)
    if not cap.isOpened():
        print(f"Could not open video: {filename}")
        return []

    fps = cap.get(cv2.CAP_PROP_FPS)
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
        
        def read_roi(coords, v_type, config="--psm 7 -c tessedit_char_whitelist=0123456789.E-"):
            x, y, w, h = coords
            x = max(0, x - 2)
            y = max(0, y - 2)
            w = w + 4
            h = h + 4
            
            roi = frame[y:y+h, x:x+w]
            processed = preprocess_image(roi)
            
            if frame_count <= 5:
                cv2.imwrite(f"debug_{v_type}_{frame_count}.png", processed)
            
            text = pytesseract.image_to_string(processed, config=config)
            
            if frame_count <= 5 and v_type in ['int', 'float']:
                print(f"  {v_type} OCR raw: '{text.strip()}'")
            
            return parse_value(text, v_type)
        
        def read_ber_roi(coords):
            x, y, w, h = coords
            x = max(0, x - 2)
            y = max(0, y - 2)
            w = w + 4
            h = h + 4
            
            roi = frame[y:y+h, x:x+w]
            processed = preprocess_ber_image(roi)
            
            if frame_count <= 5:
                cv2.imwrite(f"debug_BER_enhanced_{frame_count}.png", processed)
                cv2.imwrite(f"debug_BER_original_{frame_count}.png", roi)
            
            config = "--psm 7 -c tessedit_char_whitelist=BERber:0123456789.E-"
            text = pytesseract.image_to_string(processed, config=config)
            
            if frame_count <= 5:
                print(f"  BER OCR raw text: '{text.strip()}'")
            
            return parse_ber_value(text)

        val_s = read_roi(S_coords, "int", config="--psm 10 -c tessedit_char_whitelist=0123456789")
        val_q = read_roi(Q_coords, "int", config="--psm 10 -c tessedit_char_whitelist=0123456789")
        val_ber = read_ber_roi(BER_coords)
        val_pwr = read_roi(PWR_coords, "float", config="--psm 7 -c tessedit_char_whitelist=0123456789.-")
        val_cn = read_roi(CN_coords, "float", config="--psm 10 -c tessedit_char_whitelist=0123456789.d")

        row = {
            "Filename": filename,
            "Timestamp": timestamp.strftime("%d/%m/%Y %H:%M:%S"),
            "Video_Time_Sec": current_sec,
            "S": val_s,
            "Q": val_q,
            "BER": val_ber,
            "PWR": val_pwr,
            "CN": val_cn
        }
        results.append(row)
        
        if frame_count % 10 == 0:
            print(f"  Processed {frame_count} frames ({current_sec/60:.1f} mins)...")
        
        current_sec += INTERVAL_SECONDS

    cap.release()
    print(f"  Extracted {len(results)} data points from {filename}")
    return results

# --- MAIN EXECUTION ---
if not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER)
    print(f"Created output folder: {OUTPUT_FOLDER}")

all_data = []
files = [f for f in os.listdir(VIDEO_FOLDER) if f.endswith(('.3gp', '.wmv', '.mp4', '.avi'))]
files.sort()

processed_files = set()
if os.path.exists(OUTPUT_FOLDER):
    processed_files = {f.replace('.csv', '') for f in os.listdir(OUTPUT_FOLDER) if f.endswith('.csv')}

print("="*70)
print("VIDEO PROCESSING STARTED")
print("="*70)
print(f"Found {len(files)} video files")
print(f"Already processed: {len(processed_files)} files")
print(f"Remaining to process: {len(files) - len(processed_files)} files")
print("="*70)

total_processed = 0
total_failed = 0
total_skipped = len(processed_files)
failed_videos = []

for i, f in enumerate(files):
    video_name = os.path.splitext(f)[0]
    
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
    
    try:
        data = process_video(full_path, f)
        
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
                            print(f"    Warning: CN={original} at idx {idx} - keeping as is")
            
            video_df = video_df.ffill()
            video_df = video_df.bfill()
            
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
        print(f"You can resume later - already processed files will be skipped.")
        break
    except Exception as e:
        print(f"  ❌ Error processing {f}: {e}")
        import traceback
        traceback.print_exc()
        total_failed += 1
        failed_videos.append((f, str(e)))
        continue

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
    print(f"Total records: {len(df):,}")
    print(f"Unique videos: {df['Filename'].nunique()}")
    print(f"Successfully processed: {total_processed} videos")
    print(f"Failed: {total_failed} videos")
    print(f"Skipped (already done): {total_skipped} videos")
    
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
        with open(failed_log, 'w') as f:
            for video, error in failed_videos:
                print(f"  - {video}: {error}")
                f.write(f"{video}: {error}\n")
        print(f"  Failed videos log saved to: {failed_log}")
    
    print("="*70)
else:
    print("\n❌ No data extracted!")
    if failed_videos:
        print(f"\nFailed videos ({len(failed_videos)}):")
        for video, error in failed_videos:
            print(f"  - {video}: {error}")
    print("="*70)