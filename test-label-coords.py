#!/usr/bin/env python
"""
This file's sole purpose is to test coordinate conversion from Label Studio to YOLO format.
Label Studio is an online video labeling interface that uses coordinates to locate objects in frames.
YOLO's coordinates are between [0, 1], so Label Studio's coordinates must be converted to this format.

If a different labeling interface is used, there is no need for this file.
"""
import cv2
import argparse

'''
    Displays an image with the proper YOLO coordinates and bounding boxes around labeled objects
    
    Parameters:
        image_path      - Path to image
        label_path      - Path to file containing Label Studio coordinates of labeled objects in image
'''
def draw_boxes(image_path, label_path):
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image {image_path}")
        return

    height, width = image.shape[:2]

    # Open label file & process each line.
    with open(label_path, 'r') as file:
        lines = file.readlines()

    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:
            print(f"Skipping invalid line: {line}")
            continue

        # YOLO format: class, x_center, y_center, w, h (all normalized to [0,1])
        cls, x_center, y_center, w, h = parts
        x_center = float(x_center) * width
        y_center = float(y_center) * height
        w = float(w) * width
        h = float(h) * height

        # Calculate top-left & bottom-right coordinates
        x1 = int(x_center - w / 2)
        y1 = int(y_center - h / 2)
        x2 = int(x_center + w / 2)
        y2 = int(y_center + h / 2)

        # Map class ID to label name (there's only one class, 0 in this case)
        label = "rhino" if cls == "0" else cls

        # Draw red rectangle & label
        cv2.rectangle(image, (x1, y1), (x2, y2), (195, 195, 255), 6)
        cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (195, 195, 255), 4)

    # Display image with bounding boxes
    display_image = cv2.resize(image, (1920,1080))  # Choose any size that fits your screen
    cv2.imshow("Bounding Boxes", display_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def main():
    parser = argparse.ArgumentParser(description="Test YOLO annotation by drawing boxes on an image.")
    parser.add_argument("--image", type=str, required=True, help="Path to image file.")
    parser.add_argument("--label", type=str, required=True, help="Path to YOLO-format label txt file.")
    args = parser.parse_args()

    draw_boxes(args.image, args.label)

if __name__ == "__main__":
    main()
