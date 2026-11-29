import torch
import torchvision
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from utils.device import get_device

print(f"PyTorch version: {torch.__version__}")
print(f"Torchvision version: {torchvision.__version__}")
print(f"Numpy version: {np.__version__}")
print(f"Pandas version: {pd.__version__}")

device = get_device()

#Create a random image batch
images = torch.randn(4, 3, 224, 224).to(device)

#Create a simple convolution layer
conv = torch.nn.Conv2d(
    in_channels=3, 
    out_channels=32, 
    kernel_size=3, 
    stride=1,
    padding=1
).to(device)

#Forward pass
output = conv(images)

print(f"Input shape: {images.shape}")
print(f"Output shape: {output.shape}")
print(f"Execution device: {output.device}")

