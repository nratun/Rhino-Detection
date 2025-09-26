#!/usr/bin/env python
"""
This file is to extract video frames and create corresponding empty txt files to create images without objects.
The reason for including these "null-images" is to reduce likelihood of false positive detections in the model.

The file also has a function that splits the amount of content used for testing and training (20% and 80% split)

The file can be entirely ignored in the event that there is already content formatted to train the model with YOLO)
"""
import os
import cv2
import argparse
import shutil

def extract_frames(video_path: str, tmp_img_folder: str, name: str)-> int:
    '''
    Extracts frames from a video and saves them in output_folder
    All frames are saved as {name}_{frame_count:05d}.jpg
    
    Parameters:
        video_path          - Path to input video
        tmp_img_folder      - Temporary folder to save extracted images
        name:               - Name of video
    
    Returns:
        saved_count         - Total number of frames saved
    '''
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return 0

    os.makedirs(tmp_img_folder, exist_ok=True)  # Create destination directory if doesn't exist
    frame_count = 0  # Number of saved images (frames)

    while True: # Iterates until end of video reached
        ret, frame = cap.read()
        if not ret:
            break

        # Save each frame with unique name (Ex. v1_00001.jpg)
        img_name = f"{name}_{frame_count:05d}.jpg"
        cv2.imwrite(os.path.join(tmp_img_folder, img_name), frame)
        frame_count += 1

    cap.release()
    print(f"Extracted {frame_count} frames from {video_path}")
    return frame_count

def create_empty_labels(tmp_label_folder: str, frame_count: int, name: str):
    '''
    Creates empty txt files for each frame of an unlabeled video

    Parameters:
        tmp_label_folder    - Temporary folder to save empty txt files
        frame_count         - Number of txt files needed total      
        name                - Name to give frames
    '''
    os.makedirs(tmp_label_folder, exist_ok=True)
    # Create an annotation file for each frame
    for i in range(frame_count):
        label_name = f"{name}_{i:05d}.txt"
        open(os.path.join(tmp_label_folder, label_name), "w").close()

def split_data(tmp_img_folder, tmp_label_folder,
               train_imgs_folder, test_imgs_folder,
               train_labels_folder, test_labels_folder,
               split_ratio=0.8):
    '''
    Splits extracted images and labels into training and testing sets

    Parameters:
        tmp_img_folder          - Folder containing all extracted images
        tmp_label_folder        - Folder containing all empty TXT files
        train_imgs_folder       - Destination folder for training images
        test_imgs_folder        - Destination folder for testing images
        train_labels_folder     - Destination folder for training labels
        test_labels_folder      - Destination folder for testing labels
        split_ratio             - Fraction of data to assign to training (default 0.8)
    '''
    # List and sort files (image and label filenames are consistent with each other)
    image_files = sorted([f for f in os.listdir(tmp_img_folder) if f.endswith(".jpg")])
    label_files = sorted([f for f in os.listdir(tmp_label_folder) if f.endswith(".txt")])

    # Create directories to store output if they don't already exist
    os.makedirs(train_imgs_folder, exist_ok=True)
    os.makedirs(test_imgs_folder, exist_ok=True)
    os.makedirs(train_labels_folder, exist_ok=True)
    os.makedirs(test_labels_folder, exist_ok=True)

    split_index = int(len(image_files) * split_ratio)

    # Place images & labels into training or testing folder based on split
    for i, (img_file, label_file) in enumerate(zip(image_files, label_files)):
        if i < split_index:
            shutil.move(os.path.join(tmp_img_folder, img_file), os.path.join(train_imgs_folder, img_file))
            shutil.move(os.path.join(tmp_label_folder, label_file), os.path.join(train_labels_folder, label_file))
        else:
            shutil.move(os.path.join(tmp_img_folder, img_file), os.path.join(test_imgs_folder, img_file))
            shutil.move(os.path.join(tmp_label_folder, label_file), os.path.join(test_labels_folder, label_file))

def main():
    parser = argparse.ArgumentParser(description="Extract frames from video and create empty labels, split into train/test.")
    parser.add_argument("--video", type=str, required=True, help="Path to the video file.")
    parser.add_argument("--split_ratio", type=float, default=0.8, help="Train split ratio (default: 0.8)")
    # Output folders
    parser.add_argument("--imgs_train", type=str, default="images/train", help="Folder for training images.")
    parser.add_argument("--imgs_test", type=str, default="images/test", help="Folder for testing images.")
    parser.add_argument("--labels_train", type=str, default="labels/train", help="Folder for training labels.")
    parser.add_argument("--labels_test", type=str, default="labels/test", help="Folder for testing labels.")
    args = parser.parse_args()

    name = os.path.splitext(os.path.name(args.video))[0]
    tmp_imgs = "tmp_imgs"
    tmp_labels = "tmp_labels"

    total_frames = extract_frames(args.video, tmp_imgs, name)
    create_empty_labels(tmp_labels, total_frames, name)
    split_data(tmp_imgs, tmp_labels,
               args.imgs_train, args.imgs_test,
               args.labels_train, args.labels_test,
               args.split_ratio)

    print(f"Processed {total_frames} frames and split into train/test sets.")

if __name__ == "__main__":
    main()
