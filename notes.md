# AR Drawing Pad - Project Summary

## Project Overview

**Augmented Reality Drawing Pad** enables real-time drawing using colored objects as virtual pens via webcam. Users can switch between Blue, Green, and Red colors, adjust brush size, and clear the canvas with simple keyboard controls.

## What It Does

- Track colored objects (markers, caps, etc.) in real-time
- Draw continuously on a persistent canvas as the object moves
- Display live feedback with crosshair indicators and HUD overlay
- Support multi-color drawing with dynamic brush size control (B/G/R keys, +/- for size, C to clear, Q to quit)

## How It Works (7-Step Pipeline)

1. **Capture**: Read webcam frames and mirror horizontally
2. **Convert**: Transform BGR to HSV (better for color filtering)
3. **Mask**: Apply HSV range bounds to create binary mask
4. **Clean**: Use erode/dilate operations to remove noise
5. **Detect**: Find largest contour and calculate centroid position
6. **Draw**: Draw lines/circles on canvas from previous to current position
7. **Display**: Blend canvas with live video at 60% opacity and show HUD

## OpenCV Functions Demonstrated

`cv2.cvtColor()` • `cv2.inRange()` • `cv2.erode()` • `cv2.dilate()` • `cv2.findContours()` • `cv2.moments()` • `cv2.line()` • `cv2.circle()` • `cv2.addWeighted()` • `cv2.VideoCapture()`

## Why No Datasets?

This is a **deterministic algorithm**, not machine learning:

- Real-time single-camera application with live data
- Simple color detection using HSV thresholds (no training needed)
- Pure computer vision algorithms, not neural networks
- Works with any colored object (user-specific adaptation)
- Focuses on algorithmic OpenCV mastery, not AI/ML

