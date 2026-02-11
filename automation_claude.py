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
    # Convert to grayscale
    gray = cv2.cvtColor(img_crop, cv2.COLOR_BGR2GRAY)
    
    # Scale up aggressively
    gray = cv2.resize(gray, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
    
    # Apply bilateral filter to reduce noise while preserving edges
    filtered = cv2.bilateralFilter(gray, 9, 75, 75)
    
    # Use multiple threshold attempts and combine them
    # Method 1: Adaptive threshold
    thresh1 = cv2.adaptiveThreshold(
        filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY_INV, 15, 3
    )
    
    # Method 2: OTSU threshold
    _, thresh2 = cv2.threshold(filtered, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Combine both methods (take the union)
    combined = cv2.bitwise_or(thresh1, thresh2)
    
    # Clean up with morphology
    kernel_close = np.ones((2, 2), np.uint8)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel_close)
    
    # Remove small noise
    kernel_open = np.ones((1, 1), np.uint8)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel_open)
    
    # Dilate slightly to connect broken characters
    kernel_dilate = np.ones((2, 2), np.uint8)
    combined = cv2.dilate(combined, kernel_dilate, iterations=1)
    
    return combined

def preprocess_image(img_crop, mode='default'):
    """
    Enhanced preprocessing with multiple strategies for different text types.
    """
    # Convert to grayscale
    gray = cv2.cvtColor(img_crop, cv2.COLOR_BGR2GRAY)
    
    # Scale up MORE aggressively (4x instead of 2x)
    gray = cv2.resize(gray, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    
    # Apply denoising BEFORE thresholding
    denoised = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
    
    # For regular numbers - use OTSU with morphology
    _, thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Apply morphological operations to clean up noise
    kernel = np.ones((2, 2), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    
    # Additional sharpening
    kernel_sharpen = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
    thresh = cv2.filter2D(thresh, -1, kernel_sharpen)
    
    return thresh

def parse_ber_value(text):
    """
    Specialized parser for BER field that extracts scientific notation.
    Handles: "Ber:1.0E-9", "BER:2.0E-8", etc.
    """
    # Clean up the text
    text = text.strip().upper()
    
    # Remove spaces and common OCR errors
    text = text.replace(" ", "")
    text = text.replace("O", "0")
    text = text.replace("o", "0")
    text = text.replace("l", "1")
    text = text.replace("I", "1")
    text = text.replace("|", "1")
    text = text.replace("S", "5")
    text = text.replace("Z", "2")
    
    # Remove "BER:" or "Ber:" prefix
    text = re.sub(r'^[Bb][Ee][Rr]:?', '', text)
    
    # Try to find scientific notation pattern
    # Pattern 1: Standard format like "1.0E-9" or "2E-8"
    match = re.search(r'(\d+\.?\d*)[Ee][-+]?(\d+)', text)
    if match:
        mantissa = match.group(1)
        exponent = match.group(2)
        sign = '-' if '-' in text[match.start():match.end()+2] else ''
        return f"{mantissa}E{sign}{exponent}"
    
    # Pattern 2: Try to extract just the numbers if E is missing
    # Look for pattern like "1.0-9" and reconstruct as "1.0E-9"
    match = re.search(r'(\d+\.?\d*)[-](\d+)', text)
    if match:
        mantissa = match.group(1)
        exponent = match.group(2)
        return f"{mantissa}E-{exponent}"
    
    # Pattern 3: Sometimes OCR reads E as 0, 8, or B
    # Look for patterns like "1.0B-9" or "1.08-9"
    match = re.search(r'(\d+\.?\d*)[0B8][-]?(\d+)', text)
    if match:
        mantissa = match.group(1)
        exponent = match.group(2)
        return f"{mantissa}E-{exponent}"
    
    return None

def parse_value(text, value_type):
    """
    Enhanced parsing with better error correction.
    """
    # Common OCR substitutions
    text = text.strip()
    text = text.replace(" ", "")
    text = text.replace("O", "0")
    text = text.replace("o", "0")
    text = text.replace("l", "1")
    text = text.replace("I", "1")
    text = text.replace("|", "1")
    text = text.replace("S", "5")
    text = text.replace("Z", "2")
    
    try:
        if value_type == "int":
            # Extract only digits
            match = re.search(r'\d+', text)
            if match:
                val = int(match.group())
                # Sanity check for S and Q (should be 0-100 range typically)
                if val > 100:
                    return None
                return val
            return None
        
        elif value_type == "float":
            # Extract float
            match = re.search(r'-?\d+\.?\d*', text)
            if match:
                val = float(match.group())
                # Sanity check for PWR and CN (typically -100 to +100 range)
                if abs(val) > 200:
                    return None
                return val
            return None
            
    except Exception as e:
        print(f"Parse error for '{text}' as {value_type}: {e}")
        return None

def process_video(filepath, filename):
    results = []
    
    # 1. Parse Start Time from Filename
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

    # Loop through video at intervals
    current_sec = 0
    frame_count = 0
    
    while current_sec < duration_sec:
        # Jump to specific time (in milliseconds)
        cap.set(cv2.CAP_PROP_POS_MSEC, current_sec * 1000)
        ret, frame = cap.read()
        
        if not ret:
            break
        
        frame_count += 1
        timestamp = start_dt + timedelta(seconds=current_sec)
        
        # --- EXTRACT DATA ---
        def read_roi(coords, v_type, config="--psm 7 -c tessedit_char_whitelist=0123456789.E-"):
            x, y, w, h = coords
            
            # Expand ROI slightly to capture full characters
            x = max(0, x - 1)
            y = max(0, y - 1)
            w = w + 2
            h = h + 2
            
            roi = frame[y:y+h, x:x+w]
            processed = preprocess_image(roi)
            
            # Save debug images for first few frames
            if frame_count <= 3:
                cv2.imwrite(f"debug_{v_type}_{frame_count}.png", processed)
            
            text = pytesseract.image_to_string(processed, config=config)
            return parse_value(text, v_type)
        
        def read_ber_roi(coords):
            """Special handler for BER field"""
            x, y, w, h = coords
            
            # Expand ROI
            x = max(0, x - 2)
            y = max(0, y - 2)
            w = w + 4
            h = h + 4
            
            roi = frame[y:y+h, x:x+w]
            processed = preprocess_ber_image(roi)
            
            # Save debug images
            if frame_count <= 5:
                cv2.imwrite(f"debug_BER_enhanced_{frame_count}.png", processed)
                # Also save the original ROI for comparison
                cv2.imwrite(f"debug_BER_original_{frame_count}.png", roi)
            
            # Use custom config for BER - allow letters, numbers, colon, dot, E, and dash
            config = "--psm 7 -c tessedit_char_whitelist=BERber:0123456789.E-"
            text = pytesseract.image_to_string(processed, config=config)
            
            # Debug: print what OCR sees
            if frame_count <= 5:
                print(f"  BER OCR raw text: '{text.strip()}'")
            
            return parse_ber_value(text)

        # Extract each value with appropriate settings
        val_s = read_roi(S_coords, "int", config="--psm 7 -c tessedit_char_whitelist=0123456789")
        val_q = read_roi(Q_coords, "int", config="--psm 7 -c tessedit_char_whitelist=0123456789")
        val_ber = read_ber_roi(BER_coords)  # Special handling for BER
        val_pwr = read_roi(PWR_coords, "float", config="--psm 7 -c tessedit_char_whitelist=0123456789.-")
        val_cn = read_roi(CN_coords, "float", config="--psm 7 -c tessedit_char_whitelist=0123456789.-d")

        # Append data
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
        
        # Progress indicator
        if frame_count % 10 == 0:
            print(f"  Processed {frame_count} frames ({current_sec/60:.1f} mins)...")
        
        current_sec += INTERVAL_SECONDS

    cap.release()
    print(f"  Extracted {len(results)} data points from {filename}")
    return results

# --- MAIN EXECUTION ---
all_data = []
files = [f for f in os.listdir(VIDEO_FOLDER) if f.endswith(('.3gp', '.wmv', '.mp4', '.avi'))]

print(f"Found {len(files)} video files")

# Process first file for testing (change [0:1] to [:] to process all)
for i, f in enumerate(files[0:1]):
    print(f"\n[{i+1}/{len(files)}] Analyzing {f}...")
    full_path = os.path.join(VIDEO_FOLDER, f)
    data = process_video(full_path, f)
    all_data.extend(data)

# Save to CSV
if all_data:
    df = pd.DataFrame(all_data)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\n✓ Done! Saved {len(df)} rows to {OUTPUT_FILE}")
    
    # Print summary statistics
    print("\n--- Summary Statistics ---")
    print(f"Total records: {len(df)}")
    print(f"\nMissing values per column:")
    print(df.isnull().sum())
    print(f"\nSample of extracted data:")
    print(df.head(10))
    
    # Print BER value distribution
    print(f"\nBER values found:")
    ber_counts = df['BER'].value_counts()
    print(ber_counts.head(10))
else:
    print("\n✗ No data extracted!")




#################################version 1 #############################
# import cv2
# import pytesseract
# import pandas as pd
# import os
# import re
# from datetime import datetime, timedelta
# import numpy as np

# # --- CONFIGURATION ---
# VIDEO_FOLDER = r"F:\New\JOS SIGNAL 2014 conv\1 FEB MAR 2014"
# OUTPUT_FILE = "signal_analysis_results.csv"
# INTERVAL_SECONDS = 30  # Extract data every 30 seconds

# # POINT THIS TO YOUR INSTALLED TESSERACT EXE
# pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# # Coordinates from your ROI selection
# S_coords = (149, 65, 12, 13)
# Q_coords = (151, 86, 10, 11)
# BER_coords = (13, 101, 42, 13)
# PWR_coords = (80, 103, 7, 10)
# CN_coords = (132, 102, 14, 11)
# # ------------------------------------------------

# def preprocess_image(img_crop, mode='default'):
#     """
#     Enhanced preprocessing with multiple strategies for different text types.
#     """
#     # Convert to grayscale
#     gray = cv2.cvtColor(img_crop, cv2.COLOR_BGR2GRAY)
    
#     # Scale up MORE aggressively (4x instead of 2x)
#     gray = cv2.resize(gray, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    
#     # Apply denoising BEFORE thresholding
#     denoised = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
    
#     if mode == 'scientific':
#         # For BER which has scientific notation - use adaptive threshold
#         thresh = cv2.adaptiveThreshold(
#             denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
#             cv2.THRESH_BINARY_INV, 11, 2
#         )
#     else:
#         # For regular numbers - use OTSU with morphology
#         _, thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
#         # Apply morphological operations to clean up noise
#         kernel = np.ones((2, 2), np.uint8)
#         thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
#         thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    
#     # Additional sharpening
#     kernel_sharpen = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
#     thresh = cv2.filter2D(thresh, -1, kernel_sharpen)
    
#     return thresh

# def parse_value(text, value_type):
#     """
#     Enhanced parsing with better error correction.
#     """
#     # Common OCR substitutions
#     text = text.strip()
#     text = text.replace(" ", "")
#     text = text.replace("O", "0")
#     text = text.replace("o", "0")
#     text = text.replace("l", "1")
#     text = text.replace("I", "1")
#     text = text.replace("|", "1")
#     text = text.replace("S", "5")
#     text = text.replace("Z", "2")
    
#     try:
#         if value_type == "int":
#             # Extract only digits
#             match = re.search(r'\d+', text)
#             if match:
#                 val = int(match.group())
#                 # Sanity check for S and Q (should be 0-100 range typically)
#                 if val > 100:
#                     return None
#                 return val
#             return None
        
#         elif value_type == "float":
#             # Extract float
#             match = re.search(r'-?\d+\.?\d*', text)
#             if match:
#                 val = float(match.group())
#                 # Sanity check for PWR and CN (typically -100 to +100 range)
#                 if abs(val) > 200:
#                     return None
#                 return val
#             return None
            
#         elif value_type == "sci":
#             # Clean up common BER OCR errors
#             text = text.replace("8ER", "BER")
#             text = text.replace("BER:", "")
#             text = text.replace("BER", "")
            
#             # Look for scientific notation pattern
#             # Pattern: optional digits, optional dot, digits, E or e, optional minus, digits
#             match = re.search(r'(\d+\.?\d*)[Ee][-]?(\d+)', text)
#             if match:
#                 return match.group(0)
            
#             # Try to extract just numbers if E notation failed
#             match = re.search(r'[\d\.]+[Ee]-?\d+', text)
#             if match:
#                 return match.group(0)
                
#             return None
            
#     except Exception as e:
#         print(f"Parse error for '{text}' as {value_type}: {e}")
#         return None

# def process_video(filepath, filename):
#     results = []
    
#     # 1. Parse Start Time from Filename
#     try:
#         parts = filename.split('-')
#         date_part = parts[0]
#         time_part = parts[1]
#         ms_part = parts[2].split('.')[0]
        
#         start_dt = datetime.strptime(f"{date_part}{time_part}", "%Y%m%d%H%M%S")
#         start_dt += timedelta(milliseconds=int(ms_part))
#     except Exception as e:
#         print(f"Skipping {filename}: Could not parse date/time. Error: {e}")
#         return []

#     cap = cv2.VideoCapture(filepath)
#     if not cap.isOpened():
#         print(f"Could not open video: {filename}")
#         return []

#     fps = cap.get(cv2.CAP_PROP_FPS)
#     total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
#     if fps == 0:
#         print(f"Invalid FPS for {filename}")
#         cap.release()
#         return []
        
#     duration_sec = total_frames / fps
    
#     print(f"Processing {filename} | Duration: {duration_sec/60:.2f} mins | FPS: {fps:.2f}")

#     # Loop through video at intervals
#     current_sec = 0
#     frame_count = 0
    
#     while current_sec < duration_sec:
#         # Jump to specific time (in milliseconds)
#         cap.set(cv2.CAP_PROP_POS_MSEC, current_sec * 1000)
#         ret, frame = cap.read()
        
#         if not ret:
#             break
        
#         frame_count += 1
#         timestamp = start_dt + timedelta(seconds=current_sec)
        
#         # --- EXTRACT DATA ---
#         def read_roi(coords, v_type, mode='default', config="--psm 7 -c tessedit_char_whitelist=0123456789.E-"):
#             x, y, w, h = coords
            
#             # Expand ROI slightly to capture full characters
#             x = max(0, x - 1)
#             y = max(0, y - 1)
#             w = w + 2
#             h = h + 2
            
#             roi = frame[y:y+h, x:x+w]
#             processed = preprocess_image(roi, mode=mode)
            
#             # Save debug images for first few frames
#             if frame_count <= 3:
#                 cv2.imwrite(f"debug_{v_type}_{frame_count}.png", processed)
            
#             text = pytesseract.image_to_string(processed, config=config)
#             return parse_value(text, v_type)

#         # Extract each value with appropriate settings
#         val_s = read_roi(S_coords, "int", config="--psm 7 -c tessedit_char_whitelist=0123456789")
#         val_q = read_roi(Q_coords, "int", config="--psm 7 -c tessedit_char_whitelist=0123456789")
#         val_ber = read_roi(BER_coords, "sci", mode='scientific', config="--psm 7 -c tessedit_char_whitelist=0123456789.E-:")
#         val_pwr = read_roi(PWR_coords, "float", config="--psm 7 -c tessedit_char_whitelist=0123456789.-")
#         val_cn = read_roi(CN_coords, "float", config="--psm 7 -c tessedit_char_whitelist=0123456789.-d")

#         # Append data
#         row = {
#             "Filename": filename,
#             "Timestamp": timestamp.strftime("%d/%m/%Y %H:%M:%S"),
#             "Video_Time_Sec": current_sec,
#             "S": val_s,
#             "Q": val_q,
#             "BER": val_ber,
#             "PWR": val_pwr,
#             "CN": val_cn
#         }
#         results.append(row)
        
#         # Progress indicator
#         if frame_count % 10 == 0:
#             print(f"  Processed {frame_count} frames ({current_sec/60:.1f} mins)...")
        
#         current_sec += INTERVAL_SECONDS

#     cap.release()
#     print(f"  Extracted {len(results)} data points from {filename}")
#     return results

# # --- MAIN EXECUTION ---
# all_data = []
# files = [f for f in os.listdir(VIDEO_FOLDER) if f.endswith(('.3gp', '.wmv', '.mp4', '.avi'))]

# print(f"Found {len(files)} video files")

# # Process first file for testing (change [0:1] to [:] to process all)
# for i, f in enumerate(files[0:1]):
#     print(f"\n[{i+1}/{len(files)}] Analyzing {f}...")
#     full_path = os.path.join(VIDEO_FOLDER, f)
#     data = process_video(full_path, f)
#     all_data.extend(data)

# # Save to CSV
# if all_data:
#     df = pd.DataFrame(all_data)
#     df.to_csv(OUTPUT_FILE, index=False)
#     print(f"\n✓ Done! Saved {len(df)} rows to {OUTPUT_FILE}")
    
#     # Print summary statistics
#     print("\n--- Summary Statistics ---")
#     print(f"Total records: {len(df)}")
#     print(f"\nMissing values per column:")
#     print(df.isnull().sum())
#     print(f"\nSample of extracted data:")
#     print(df.head(10))
# else:
#     print("\n✗ No data extracted!")