import torch
import torch.nn as nn
from torchvision import models

def get_meds_classifier(num_classes):
    classifier = models.resnet18(pretrained=True)

    for param in classifier.parameters():
        param.requires_grad = False

    classifier.fc = nn.Linear(classifier.fc.in_features, num_classes)

    for param in classifier.fc.parameters():
        param.requires_grad = True
        
    return classifier