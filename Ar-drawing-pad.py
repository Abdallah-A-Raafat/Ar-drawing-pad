"""
AR Drawing Pad - Augmented Reality Drawing with OpenCV
=====================================================
Topic:   Functions of OpenCV
Project: Augmented Reality Drawing Pad

How it works:
  1. Capture webcam frame
  2. Convert BGR → HSV (better for color filtering)
  3. Create a mask for a chosen color (default: blue cap/marker)
  4. Find the largest contour in the mask → get its center
  5. Draw a trail on a persistent canvas layer
  6. Merge the canvas with the live frame and display

Controls:
  [C]  - Clear the canvas
  [B]  - Switch color to BLUE object
  [G]  - Switch color to GREEN object
  [R]  - Switch color to RED object
  [+]  - Increase brush size
  [-]  - Decrease brush size
  [Q]  - Quit

Requirements:
  pip install opencv-python numpy
"""

import cv2
import numpy as np

# ─────────────────────────────────────────────
#  HSV color ranges for tracking
#  HSV = Hue (color), Saturation, Value (brightness)
#  Use cv2.inRange(hsv_frame, lower, upper) to isolate a color
# ─────────────────────────────────────────────
COLOR_PROFILES = {
    "blue": {
        "lower": np.array([100, 120, 70]),   # lower HSV bound
        "upper": np.array([130, 255, 255]),  # upper HSV bound
        "draw_color": (255, 100, 0),         # BGR color for the drawn line
        "label": "Blue",
    },
    "green": {
        "lower": np.array([40, 70, 70]),
        "upper": np.array([80, 255, 255]),
        "draw_color": (0, 200, 50),
        "label": "Green",
    },
    "red": {
        # Red wraps around in HSV (near 0° and near 180°), so we use two ranges
        "lower":  np.array([0,   120, 70]),
        "upper":  np.array([10,  255, 255]),
        "lower2": np.array([170, 120, 70]),
        "upper2": np.array([180, 255, 255]),
        "draw_color": (0, 60, 220),
        "label": "Red",
    },
}

# ─────────────────────────────────────────────
#  Settings
# ─────────────────────────────────────────────
MIN_CONTOUR_AREA = 500    # ignore tiny blobs (noise)
BRUSH_SIZE       = 8      # radius of the drawing circle
OPACITY          = 0.6    # how transparent the drawing canvas is (0=invisible, 1=solid)
ACTIVE_COLOR     = "blue" # default tracking color

# ─────────────────────────────────────────────
#  Helper: get color mask
# ─────────────────────────────────────────────
def get_color_mask(hsv_frame, color_name):
    """
    Returns a binary mask where white pixels = detected color.
    Handles red's dual-range wrapping automatically.
    """
    profile = COLOR_PROFILES[color_name]
    mask = cv2.inRange(hsv_frame, profile["lower"], profile["upper"])

    # Red wraps around hue 0/180, so combine two masks
    if color_name == "red":
        mask2 = cv2.inRange(hsv_frame, profile["lower2"], profile["upper2"])
        mask  = cv2.bitwise_or(mask, mask2)

    # Morphological operations: remove small noise and fill holes
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.erode(mask, kernel, iterations=1)   # shrink blobs (removes noise)
    mask = cv2.dilate(mask, kernel, iterations=2)  # grow back remaining blobs

    return mask


# ─────────────────────────────────────────────
#  Helper: get centroid of the largest contour
# ─────────────────────────────────────────────
def get_tip_position(mask):
    """
    Finds the largest blob in the mask and returns its center (cx, cy).
    Returns None if no valid contour found.
    """
    # Find all contours in the binary mask
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    # Pick the largest contour by area
    largest = max(contours, key=cv2.contourArea)

    if cv2.contourArea(largest) < MIN_CONTOUR_AREA:
        return None  # too small, likely noise

    # Use image moments to find the centroid
    M  = cv2.moments(largest)
    if M["m00"] == 0:
        return None  # avoid division by zero

    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])
    return (cx, cy)


# ─────────────────────────────────────────────
#  Helper: draw HUD (heads-up display)
# ─────────────────────────────────────────────
def draw_hud(frame, color_name, brush_size):
    """
    Draws a small info panel in the top-left corner.
    """
    profile  = COLOR_PROFILES[color_name]
    h, w     = frame.shape[:2]
    panel    = frame.copy()

    # Semi-transparent dark background
    cv2.rectangle(panel, (8, 8), (310, 90), (20, 20, 20), -1)
    cv2.addWeighted(panel, 0.55, frame, 0.45, 0, frame)

    # Text info
    cv2.putText(frame, f"Tracking: {profile['label']}",
                (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, profile["draw_color"], 2)
    cv2.putText(frame, f"Brush size: {brush_size}  |  [+][-] to change",
                (16, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(frame, "[C]lear  [B]lue  [G]reen  [R]ed  [Q]uit",
                (16, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)


# ─────────────────────────────────────────────
#  Main loop
# ─────────────────────────────────────────────
def main():
    global ACTIVE_COLOR, BRUSH_SIZE

    # Open the default webcam (index 0)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return

    # Read one frame just to get dimensions
    ret, frame = cap.read()
    if not ret:
        print("ERROR: Could not read from webcam.")
        cap.release()
        return

    h, w = frame.shape[:2]

    # The drawing canvas: same size as the frame, starts black (transparent)
    canvas = np.zeros((h, w, 3), dtype=np.uint8)

    prev_point = None  # previous tip position for smooth line drawing

    print("AR Drawing Pad started. Hold a colored object in front of the webcam.")
    print("Controls: [C] Clear | [B] Blue | [G] Green | [R] Red | [+/-] Brush | [Q] Quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Mirror the frame so it feels more natural (like a mirror)
        frame = cv2.flip(frame, 1)

        # ── Step 1: Convert to HSV ──────────────────────────────
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # ── Step 2: Get color mask ──────────────────────────────
        mask = get_color_mask(hsv, ACTIVE_COLOR)

        # ── Step 3: Find the tip position ──────────────────────
        tip = get_tip_position(mask)

        # ── Step 4: Draw on canvas ──────────────────────────────
        if tip is not None:
            draw_color = COLOR_PROFILES[ACTIVE_COLOR]["draw_color"]

            if prev_point is not None:
                # Draw a thick line from previous point to current point
                # This gives a smooth, continuous stroke
                cv2.line(canvas, prev_point, tip, draw_color, BRUSH_SIZE * 2)

            # Draw a filled circle at the current tip (smooth endpoint)
            cv2.circle(canvas, tip, BRUSH_SIZE, draw_color, -1)
            prev_point = tip
        else:
            # Object not detected; lift the "pen"
            prev_point = None

        # ── Step 5: Overlay canvas onto the live frame ──────────
        # addWeighted blends two images: output = α*src1 + β*src2 + γ
        merged = cv2.addWeighted(frame, 1.0, canvas, OPACITY, 0)

        # ── Step 6: Visual feedback – circle at tip position ────
        if tip is not None:
            draw_color = COLOR_PROFILES[ACTIVE_COLOR]["draw_color"]
            # Outer ring (white) + inner dot (draw color) = crosshair indicator
            cv2.circle(merged, tip, BRUSH_SIZE + 6, (255, 255, 255), 2)
            cv2.circle(merged, tip, BRUSH_SIZE,     draw_color,      -1)

        # ── Step 7: HUD overlay ─────────────────────────────────
        draw_hud(merged, ACTIVE_COLOR, BRUSH_SIZE)

        # ── Step 8: Show the mask in a small debug window ───────
        mask_display = cv2.resize(mask, (w // 4, h // 4))
        mask_display = cv2.cvtColor(mask_display, cv2.COLOR_GRAY2BGR)
        merged[8:8 + h // 4, w - w // 4 - 8: w - 8] = mask_display

        cv2.imshow("AR Drawing Pad", merged)

        # ── Keyboard controls ───────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('c'):
            # Clear the canvas
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            prev_point = None
            print("Canvas cleared.")
        elif key == ord('b'):
            ACTIVE_COLOR = "blue"
            prev_point   = None
            print("Tracking: Blue")
        elif key == ord('g'):
            ACTIVE_COLOR = "green"
            prev_point   = None
            print("Tracking: Green")
        elif key == ord('r'):
            ACTIVE_COLOR = "red"
            prev_point   = None
            print("Tracking: Red")
        elif key == ord('+') or key == ord('='):
            BRUSH_SIZE = min(BRUSH_SIZE + 2, 40)
        elif key == ord('-'):
            BRUSH_SIZE = max(BRUSH_SIZE - 2, 2)

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("Goodbye!")


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    main()