# import cv2

# # REPLACE THIS WITH THE PATH TO ONE OF YOUR VIDEOS
# video_path = r"F:\New\JOS SIGNAL 2014 conv\1 FEB MAR 2014\20140209-230007-15.3gp"

# cap = cv2.VideoCapture(video_path)
# ret, frame = cap.read()

# if not ret:
#     print("Failed to load video.")
# else:
#     print("Draw a box around 'S' value and press ENTER. Then repeat for Q, BER, PWR, CN.")
    
#     # Select ROIs
#     # The order you draw them matters! 
#     # Draw order: 1. Strength (S), 2. Quality (Q), 3. BER, 4. PWR, 5. CN
#     rois = cv2.selectROIs("Select ROIs", frame, showCrosshair=True, fromCenter=False)
    
#     # Print the coordinates to use in the main script
#     roi_names = ["S_coords", "Q_coords", "BER_coords", "PWR_coords", "CN_coords"]
#     print("\n--- COPY THESE COORDINATES INTO THE MAIN SCRIPT ---")
#     for name, rect in zip(roi_names, rois):
#         print(f"{name} = {tuple(rect)}")
        
#     cv2.destroyAllWindows()
# cap.release()


import cv2

# --- CONFIGURATION ---
# REPLACE THIS WITH THE PATH TO ONE OF YOUR VIDEOS
video_path = r"F:\New\JOS SIGNAL 2014 conv\1 FEB MAR 2014\20140209-230007-15.3gp"
SCALE_FACTOR = 2  # Makes the window 4 times bigger
# ---------------------

cap = cv2.VideoCapture(video_path)
ret, frame = cap.read()

if not ret:
    print("Failed to load video.")
else:
    # 1. Get original dimensions
    height, width = frame.shape[:2]
    
    # 2. Create a big version of the frame for display
    big_frame = cv2.resize(frame, (width * SCALE_FACTOR, height * SCALE_FACTOR), interpolation=cv2.INTER_NEAREST)

    print(f"Displaying frame at {SCALE_FACTOR}x zoom.")
    print("1. Draw a box around 'S' value and press ENTER (or SPACE).")
    print("2. Repeat for Q, BER, PWR, CN (in that order!).")
    print("3. Press ESC when done.")
    
    # 3. Select ROIs on the BIG frame
    # Note: selectROIs returns a list of rectangles (x, y, w, h)
    rois_big = cv2.selectROIs("Select ROIs (Zoomed)", big_frame, showCrosshair=True, fromCenter=False)
    
    # 4. Scale the coordinates back down to original size
    roi_names = ["S_coords", "Q_coords", "BER_coords", "PWR_coords", "CN_coords"]
    
    print("\n\n--- COPY THESE COORDINATES INTO THE MAIN SCRIPT ---")
    print("# These have been automatically scaled back to the original video size")
    
    if len(rois_big) < 5:
        print(f"WARNING: You only selected {len(rois_big)} boxes. You need 5.")
    
    for i, rect in enumerate(rois_big):
        if i >= len(roi_names): break
        
        # Unpack the big coordinates
        x_big, y_big, w_big, h_big = rect
        
        # Divide by scale factor to get original coordinates
        x = int(x_big / SCALE_FACTOR)
        y = int(y_big / SCALE_FACTOR)
        w = int(w_big / SCALE_FACTOR)
        h = int(h_big / SCALE_FACTOR)
        
        print(f"{roi_names[i]} = ({x}, {y}, {w}, {h})")
        
    cv2.destroyAllWindows()
cap.release()