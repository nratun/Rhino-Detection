#!/usr/bin/env python
"""
This file contains the bulk of the frame extraction and label assigning functions.
It also has a function that splits the amount of content used for testing and training (20% and 80% split)

If a different annotation platform from Label Studio is used or the data has already been labeled,
the functions will need to be modified to accommodate how the data is formatted (or can be entirely ignored
in the event that all photos and labels are already formatted to train the model with YOLO)
"""
import cv2
import json
import os
import argparse
import shutil

def extract_frames(json_path: str, video_path: str, output_folder: str)-> int:
    '''
    Extracts frames from a video and saves them in output_folder
    All frames are saved as r{id}_{frame_index:05d}.jpg
    
    Parameters:
        json_path       - Path to JSON annotation file (to get labeled video id and total_frames)
        video_path      - Path to input video
        output_folder   - Folder to save extracted images
    
    Returns:
        saved_count     - Total number of frames saved
    '''
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return 0

    os.makedirs(output_folder, exist_ok=True) # Create destination directory if doesn't exist

    with open(json_path, 'r') as f: # Open JSON containing labeled data
        data = json.load(f)
    
    vid_id = data["id"] # Used to identify which images belong to which video
    total_frames = int(data["annotations"][0]["result"][0]["value"]["framesCount"])
    
    saved_count = 0 # Number of saved images (frames)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or saved_count >= total_frames:
            break  # End of video or reached expected frame count

        # Save each frame with unique name (Ex. r1_00001.jpg)
        frame_filename = os.path.join(output_folder, f"r{vid_id}_{saved_count:05d}.jpg")
        cv2.imwrite(frame_filename, frame)
        saved_count += 1

    cap.release()
    print(f"Extracted {saved_count} frames from {video_path}")
    return saved_count

def convert_annotations(json_path: str, output_folder: str)-> int:
    '''
    Converts a JSON annotation file (from Label Studio) into YOLO-format TXT files
    Creates one annotation file per frame (for images with no labels, creates empty file)
    
    Parameters:
        json_path       - Path to JSON annotation file (to get labeled video id and total_frames)
        output_folder   - Folder to save extracted labels
    
    Returns:
        total_frames    - Total number of label files created
    '''
    with open(json_path, 'r') as f: # Open JSON containing labeled data
        data = json.load(f)

    os.makedirs(output_folder, exist_ok=True) # Create destination directory if doesn't exist

    vid_id = data["id"] # Used to identify which labels belong to which video
    total_frames = int(data["annotations"][0]["result"][0]["value"]["framesCount"])
    results = data["annotations"][0]["result"]

    # Dictionary to hold labels for each frame (a frame may have multiple labeled objects)
    frame_labels = {}

    # Process each result (each result = one labeled object)
    for r in results:
        sequence = r["value"]["sequence"]  # Each result has its own sequence of bounding boxes
        for i, bbox in enumerate(sequence):
            frame_num = int(bbox["frame"])
            x, y, w, h = bbox["x"], bbox["y"], bbox["width"], bbox["height"]

            # Convert to YOLO format (all values normalized to 0–1)
            x_center = (x + w / 2) / 100
            y_center = (y + h / 2) / 100
            w_norm = w / 100
            h_norm = h / 100
            yolo_line = f"0 {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}"

            # For disabled boxes, just add label once (label not interpolated across framces)
            if not bbox["enabled"]:
                frame_labels.setdefault(frame_num, []).append(yolo_line)
                continue

            # Determine how many frames the same bounding box is valid
            if i + 1 < len(sequence):
                next_frame_num = int(sequence[i + 1]["frame"]) # The next frame that has a changed location
            else:
                next_frame_num = total_frames # Bounding box location same all the way until end of video

            for f in range(frame_num, next_frame_num):
                frame_labels.setdefault(f, []).append(yolo_line)

    # Create an annotation file for each frame (0 to total_frames-1)
    for frame in range(total_frames):
        txt_filename = os.path.join(output_folder, f"r{vid_id}_{frame:05d}.txt")
        # If there is no annotation for the frame, write an empty file
        lines = frame_labels.get(frame, [])
        with open(txt_filename, "w") as f_out:
            f_out.write("\n".join(lines))
    
    print(f"Converted annotations saved to {output_folder}")
    return total_frames

def split_data(source_imgs_folder: str, source_labels_folder: str,
               train_imgs_folder: str, test_imgs_folder: str,
               train_labels_folder: str, test_labels_folder: str,
               split_ratio=0.8):
    '''
    Splits extracted images and labels into training and testing sets
    Ensures number of label files and images are consistent (neither is more/less)
    Excess files are removed
    
    Parameters:
        source_imgs_folder      - Folder containing all extracted images
        source_labels_folder    - Folder containing all annotation TXT files
        train_imgs_folder       - Destination folder for training images
        test_imgs_folder        - Destination folder for testing images
        train_labels_folder     - Destination folder for training labels
        test_labels_folder      - Destination folder for testing labels
        split_ratio             - Fraction of data to assign to training (default 0.8)
    '''
    # Create destination directories
    for folder in [train_imgs_folder, test_imgs_folder, train_labels_folder, test_labels_folder]:
        os.makedirs(folder, exist_ok=True)

    # List & sort files (image and label filenames are consistent with each other)
    image_files = sorted([f for f in os.listdir(source_imgs_folder) if f.endswith(".jpg")])
    label_files = sorted([f for f in os.listdir(source_labels_folder) if f.endswith(".txt")])

    # Remove excess label files if there are more labels than images
    if len(label_files) > len(image_files):
        extra = label_files[len(image_files):]
        for f in extra:
            os.remove(os.path.join(source_labels_folder, f))
        label_files = label_files[:len(image_files)]

    num_files = len(image_files)
    split_index = int(num_files * split_ratio)

    # Place images into training or testing folder based on split
    for i, filename in enumerate(image_files):
        src_path = os.path.join(source_imgs_folder, filename)
        if i < split_index:
            dest_path = os.path.join(train_imgs_folder, filename)
        else:
            dest_path = os.path.join(test_imgs_folder, filename)
        shutil.move(src_path, dest_path)

    # Place labels into training or testing folder based on split
    for i, filename in enumerate(label_files):
        src_path = os.path.join(source_labels_folder, filename)
        if i < split_index:
            dest_path = os.path.join(train_labels_folder, filename)
        else:
            dest_path = os.path.join(test_labels_folder, filename)
        shutil.move(src_path, dest_path)

    print(f"Split {num_files} images and {len(label_files)} labels into train/test sets.")

def main():
    parser = argparse.ArgumentParser(description="Extract frames from video and convert JSON annotations to YOLO format, then split into train/test sets.")
    parser.add_argument("--video", type=str, required=True, help="Path to the video file.")
    parser.add_argument("--json", type=str, required=True, help="Path to the JSON annotation file.")
    # Folders for initial extraction
    parser.add_argument("--images", type=str, default="images_all", help="Folder to save all extracted images.")
    parser.add_argument("--labels", type=str, default="labels_all", help="Folder to save all converted label files.")
    # Destination folders for split data
    parser.add_argument("--imgs_train", type=str, default="images/train", help="Folder for training images.")
    parser.add_argument("--imgs_test", type=str, default="images/test", help="Folder for testing images.")
    parser.add_argument("--labels_train", type=str, default="labels/train", help="Folder for training labels.")
    parser.add_argument("--labels_test", type=str, default="labels/test", help="Folder for testing labels.")
    parser.add_argument("--split_ratio", type=float, default=0.8, help="Train split ratio (default 0.8).")
    args = parser.parse_args()

    # Extract frames & convert annotations (without splitting)
    total_extracted = extract_frames(args.json, args.video, args.images)
    total_annotated = convert_annotations(args.json, args.labels)
    print(f"Total frames: {total_extracted}, Total annotations: {total_annotated}")

    # Split data into train/test sets
    split_data(args.images, args.labels,
               args.imgs_train, args.imgs_test,
               args.labels_train, args.labels_test,
               args.split_ratio)

if __name__ == "__main__":
    main()
