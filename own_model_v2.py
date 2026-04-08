import os
import numpy as np
import torch
import albumentations as A
import cv2
from albumentations.pytorch import ToTensorV2
from torch import nn, optim
from torch.utils.data import DataLoader, random_split, ConcatDataset, Dataset
from torchvision import datasets

# Constants
MEAN = (0.1307, 0.1307, 0.1307)
STD = (0.3081, 0.3081, 0.3081)
HEIGHT = 28
WIDTH = 28
BATCH_SIZE = 32
NUM_EPOCHS = 10
BEST_MODEL_PATH = 'best_model_v2.pt'
AUGMENTATIONS_PER_IMAGE = 1000


class RandomColorize:
    def __call__(self, img):
        digit_mask = img > 0
        rgb = np.stack([img, img, img], axis=-1).astype(np.float32)
        digit_color = np.random.uniform(0.5, 1.0, 3)
        bg_color = np.random.uniform(0.0, 0.5, 3)
        out = np.where(digit_mask[..., None], rgb * digit_color, bg_color * 255)
        return out.astype(np.uint8)


class AlbumentationsTransform:
    def __init__(self, transform, colorize=False):
        self.transform = transform
        self.colorize = colorize
        self._colorize = RandomColorize()

    def __call__(self, img):
        img = np.array(img)
        if self.colorize:
            img = self._colorize(img)
        else:
            img = np.stack([img, img, img], axis=-1)
        augmented = self.transform(image=img)
        return augmented['image']


# Augmentation pipeline for own dataset images
own_dataset_transform = A.Compose([
    A.HorizontalFlip(p=0.3),
    A.Affine(translate_percent=(-0.2, 0.2), p=0.7),
    A.Rotate(limit=(-20, 20), interpolation=cv2.INTER_AREA,
             border_mode=cv2.BORDER_CONSTANT, fill=0, p=0.8),
    A.ColorJitter(brightness=0.4, contrast=0.5, saturation=0.4, hue=0.1, p=0.8),
    A.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=0.3),
    A.GaussianBlur(blur_limit=(3, 7), p=0.2),
    A.MotionBlur(blur_limit=(3, 7), p=0.2),
    A.GaussNoise(std_range=(0.01, 0.1), mean_range=(0.0, 0.05), p=0.2),
    A.Resize(height=HEIGHT, width=WIDTH),
    A.Normalize(mean=MEAN, std=STD),
    ToTensorV2(),
])

train_transform = AlbumentationsTransform(A.Compose([
    A.OneOf([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
    ], p=0.5),
    A.Affine(translate_percent=(-0.2, 0.2), p=0.5),
    A.Rotate(limit=(-15, 15), interpolation=cv2.INTER_AREA,
             border_mode=cv2.BORDER_CONSTANT, fill=0, p=0.5),
    A.OneOf([
        A.ColorJitter(brightness=0.3, contrast=0.5, p=0.5),
    ], p=1),
    A.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=0.2),
    A.GaussianBlur(blur_limit=(3, 7), p=0.1),
    A.MotionBlur(blur_limit=(3, 7), p=0.1),
    A.GaussNoise(std_range=(0.01, 0.1), mean_range=(0.0, 0.05), p=0.1),
    A.Resize(height=HEIGHT, width=WIDTH),
    A.Normalize(mean=MEAN, std=STD),
    ToTensorV2(),
]), colorize=True)

valid_test_transform = AlbumentationsTransform(A.Compose([
    A.Resize(height=HEIGHT, width=WIDTH),
    A.Normalize(mean=MEAN, std=STD),
    ToTensorV2(),
]))

# Label mapping for own dataset filenames
LABEL_MAP = {
    'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4,
    'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9,
}


class OwnDataset(Dataset):
    def __init__(self, folder, label_map, transform, augmentations_per_image=1000):
        self.samples = []
        for filename in os.listdir(folder):
            if not filename.endswith('.png'):
                continue
            name = os.path.splitext(filename)[0]
            word = name.split('_')[0]  # extract digit name before '_'
            if word not in label_map:
                print(f"Warning: skipping unknown file {filename}")
                continue
            img = cv2.imread(os.path.join(folder, filename))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            label = label_map[word]
            for _ in range(augmentations_per_image):
                self.samples.append((img, label))
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img, label = self.samples[idx]
        augmented = self.transform(image=img)
        return augmented['image'], label


# Datasets
grayscale_train = datasets.MNIST('data', train=True, download=True, transform=AlbumentationsTransform(A.Compose([
    A.OneOf([A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5)], p=0.5),
    A.Affine(translate_percent=(-0.2, 0.2), p=0.5),
    A.Rotate(limit=(-15, 15), interpolation=cv2.INTER_AREA, border_mode=cv2.BORDER_CONSTANT, fill=0, p=0.5),
    A.OneOf([A.ColorJitter(brightness=0.3, contrast=0.5, p=0.5)], p=1),
    A.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=0.2),
    A.GaussianBlur(blur_limit=(3, 7), p=0.1),
    A.MotionBlur(blur_limit=(3, 7), p=0.1),
    A.GaussNoise(std_range=(0.01, 0.1), mean_range=(0.0, 0.05), p=0.1),
    A.Resize(height=HEIGHT, width=WIDTH),
    A.Normalize(mean=MEAN, std=STD),
    ToTensorV2(),
]), colorize=False))
colorized_train_1 = datasets.MNIST('data', train=True, download=True, transform=train_transform)
colorized_train_2 = datasets.MNIST('data', train=True, download=True, transform=train_transform)
colorized_train_3 = datasets.MNIST('data', train=True, download=True, transform=train_transform)
own_train = OwnDataset('own_dataset', LABEL_MAP, own_dataset_transform, AUGMENTATIONS_PER_IMAGE)

full_train = ConcatDataset([grayscale_train, colorized_train_1, colorized_train_2, colorized_train_3, own_train])
test_dataset = datasets.MNIST('data', train=False, download=True, transform=valid_test_transform)

train_size = int(0.8 * len(full_train))
val_size = len(full_train) - train_size
train_dataset, valid_dataset = random_split(full_train, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"Own dataset size: {len(own_train)}")
print(f"Train: {len(train_dataset)}, Val: {len(valid_dataset)}, Test: {len(test_dataset)}")


import matplotlib.pyplot as plt


def visualize_image_grid(dataset, rows, cols, title, mean=MEAN, std=STD):
    indices = np.random.randint(0, len(dataset), size=rows * cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
    fig.suptitle(title, fontsize=14)
    for ax, idx in zip(axes.flatten(), indices):
        image, label = dataset[idx]
        image = image.permute(1, 2, 0)
        image = image * torch.Tensor(std) + torch.Tensor(mean)
        image = image.clamp(0, 1)
        ax.imshow(image.numpy())
        ax.set_title(f"class {label}")
        ax.axis('off')
    plt.tight_layout()
    plt.show()


visualize_image_grid(own_train, rows=4, cols=6, title='Own Dataset')
visualize_image_grid(train_dataset, rows=4, cols=6, title='Train Dataset')
visualize_image_grid(valid_dataset, rows=4, cols=6, title='Validation Dataset')
visualize_image_grid(test_dataset, rows=4, cols=6, title='Test Dataset')


class CustomModel(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(192, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.adaptive_avg_pool2d = nn.AdaptiveAvgPool2d((6, 6))
        self.flatten = nn.Flatten(start_dim=1)
        self.classifier = nn.Sequential(
            nn.Dropout(),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.adaptive_avg_pool2d(x)
        x = self.flatten(x)
        x = self.classifier(x)
        return x


def evaluation(model, loader, criterion, device, phase='Valid'):
    model.eval()
    predictions = []
    ground_truth = []
    with torch.no_grad():
        total_loss = 0
        total = 0
        correct = 0
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            total += images.size(0)
            _, preds = torch.max(outputs, 1)
            predictions.extend(preds.cpu().numpy())
            ground_truth.extend(labels.cpu().numpy())
            correct += (preds == labels).sum().item()
        accuracy = correct / total
        loss = total_loss / total
        print(f'{phase} Accuracy={accuracy:<10.4f}  Loss={loss:<10.4f}')
        return {
            'loss': loss,
            'accuracy': accuracy,
            'ground_truth': ground_truth,
            'predictions': predictions,
        }


def training(model, train_loader, valid_loader, criterion, optimizer, device, epochs, best_model_path):
    best_loss = torch.inf
    best_results = None
    epochs_without_improvement = 0
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        total = 0
        correct = 0
        for batch_index, (images, labels) in enumerate(train_loader):
            optimizer.zero_grad()
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * images.size(0)
            total += images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()

        accuracy = correct / total
        loss = total_loss / total
        print(f'{epoch:<4} Train Accuracy={accuracy:<10.4f}  Loss={loss:<10.4f}')
        results = evaluation(model, valid_loader, criterion, device)

        if results['loss'] < best_loss:
            torch.save(model, best_model_path)
            best_loss = results['loss']
            best_results = results
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= 3:
                print(f'Early stopping at epoch {epoch}: no improvement for 3 epochs.')
                break
        print()

    return best_results


if __name__ == '__main__':
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    model = CustomModel().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    best_results = training(model, train_loader, valid_loader, criterion, optimizer, device, NUM_EPOCHS, BEST_MODEL_PATH)
    print("Training complete.")
    print(f"Best Val Accuracy: {best_results['accuracy']:.4f}  Loss: {best_results['loss']:.4f}")
