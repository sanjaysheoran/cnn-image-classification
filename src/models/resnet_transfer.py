import torch
import torch.nn as nn

from torchvision.models import resnet50, ResNet50_Weights

def create_resnet50(num_classes=6, freeze_backbone=True):

    # Load the pre-trained ResNet50 model
    weights = ResNet50_Weights.IMAGENET1K_V2  # Use pre-trained weights
    model = resnet50(weights=weights)

    # Freeze pretrained layers
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # Get input features of the original classifier
    num_features = model.fc.in_features

    model.fc = nn.Linear(num_features, num_classes)

    return model