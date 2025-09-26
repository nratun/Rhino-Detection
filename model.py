#!/usr/bin/env python
"""
This is the file that deals with training the model. Depending on the device used to train the model and the
training content provided, parameters will need to be adjusted to yield the most effective results

Keep in mind, the parameters below were used with the amount of training data in mind and the hardware.
"""
import torch
from ultralytics import YOLO

print(torch.cuda.current_device()) # Check hardware before training

model = YOLO('yolo11n.pt') # Use most recent pretrained YOLO model

# Train model on human dataset
model.train(
    data="VisDrone.yaml",
    epochs=300,       # Total epochs, depending on the data the model may not benefit from many epochs
    batch=32,         # 64 may take too long for training depending on amount of content & hardware
    imgsz=640,        # increase to 960 for better result, but longer training
    cache="disk",     # can use ram instead
    workers=0,        # Depending on hardward, can cause issues with "AMP check" during training if > 0
    save_period=5,    # Save model every 5 epochs, can be adjusted to save less periodically
    verbose=True
)

# Train model on rhino dataset
model.train(
    data="data.yaml",
    epochs=300,
    batch=32,
    imgsz=960,
    cache="disk",
    workers=0,
    save_period=10,
    verbose=True
)