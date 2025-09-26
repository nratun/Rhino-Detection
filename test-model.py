#!/usr/bin/env python
"""
This file is for testing the trained model with various media to see how well it performs.
Media can take the form of photos, videos, live content (there's a separate py file for screen capture)
"""
from ultralytics import YOLO
import cv2

# Load the model that has been trained
model = YOLO("runs/detect/train/weights/best.pt")

'''
To test the trained model on a list of photos:
'''
# List of image paths to test
image_paths = [
    "rhino-footage/Tests/rhinos-test.jpg"
] # Add a path for each photo you'd like to test

# Run inference on each image
for image_path in image_paths:
    results = model(image_path)
    result_image = results[0].plot()

    # Show result
    cv2.imshow("YOLO Prediction", result_image)
    cv2.waitKey(0)  # Press any key to move to next
    cv2.destroyAllWindows()

'''
To test the trained model on videos:
'''
# Input & output paths
video_path = "rhino-footage/Tests/t3.mp4"
output_path = "rhino-footage/Tests/t3-output.mp4"  # Save as MP4

# Open the video
cap = cv2.VideoCapture(video_path)

# Get video properties
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Define MP4 video writer
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # MP4 codec
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

# Process each frame until video is over
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Run inference & plot results
    results = model(frame)
    annotated_frame = results[0].plot()

    # Show the frame
    cv2.imshow("YOLO Video Prediction", annotated_frame)

    # Save the frame
    out.write(annotated_frame)

    # Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Close captures & terminate session
cap.release()
out.release()
cv2.destroyAllWindows()