import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision.transforms import Compose, Resize, ToTensor, Normalize

mean = [0.485, 0.456, 0.406] # ImageNet stats
std = [0.229, 0.224, 0.225]
im_size = 224
b_s = 32
test_p = "./data/test"
train_p = "./data/train"
num_w = 2

train_transform = Compose([
    Resize((im_size, im_size)),
    ToTensor(),
    Normalize(mean=mean, std=std)
])

test_transform = Compose([
    Resize((im_size, im_size)),
    ToTensor(),
    Normalize(mean=mean, std=std)
])

class PillsDataset(ImageFolder):
     def __init__(self, root, transform=None):
        super().__init__(root=root, transform=transform)


def get_data(train_path=train_p, test_path=test_p,
                    batch_size=b_s, num_workers=num_w):

    train_dataset = PillsDataset(train_path, transform=train_transform)
    test_dataset = PillsDataset(test_path, transform=test_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size,
                             shuffle=False, num_workers=num_workers)

    return train_loader, test_loader, train_dataset, test_dataset


