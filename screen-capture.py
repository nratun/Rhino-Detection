#!/usr/bin/env python
"""
This script foos the given bars [2]

Usage: myscript.py BAR1 BAR2
"""
import cv2
from ultralytics import YOLO
import numpy as np
import mss
import time

# Load trained YOLO model
model = YOLO('runs/detect/train3/weights/best.pt')

def capture_screen():
    with mss.mss() as sct:
        monitor = sct.monitors[0]  # Full screen capture

        while True:
            start_time = time.time()  # Track loop timing

            screenshot = sct.grab(monitor)
            frame = np.array(screenshot)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)  # Convert to OpenCV format

            # Reduce frame size for faster detection
            frame_resized = cv2.resize(frame, (frame.shape[1] // 2, frame.shape[0] // 2))

            # Run YOLO detection
            results = model(frame_resized)

            for result in results:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = box.conf[0].item()
                    cls = int(box.cls[0].item())
                    label = f"{model.names[cls]} {conf:.2f}"

                    # Scale box back to original resolution
                    x1, x2 = x1 * 2, x2 * 2
                    y1, y2 = y1 * 2, y2 * 2

                    # Draw bounding box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            object_count = len(results[0].boxes)
            cv2.putText(frame, f"Objects: {object_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            # Show screen detection
            cv2.imshow("Live Screen Detection", frame)

            # Print debug info
            print(f"Detected {object_count} objects")

            # Exit on 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

            # Limit frame rate to 2 FPS
            elapsed_time = time.time() - start_time
            time.sleep(max(0, 0.5 - elapsed_time))

    cv2.destroyAllWindows()
'''
# Load test image
img_path = '/Users/ranatuncer/Documents/Rhino-Detection/images/test/r1_00026.jpg'
img = cv2.imread(img_path)

# Run detection
results = model(img)

# Display bounding boxes
for result in results:
    for box in result.boxes:
        print(f"Detected {model.names[int(box.cls[0].item())]} with confidence {box.conf[0].item()}")

# Show image
cv2.imshow("Detection", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
'''

# Run screen capture
capture_screen()
