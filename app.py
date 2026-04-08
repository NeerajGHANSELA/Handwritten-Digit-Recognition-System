import gradio as gr
import torch
import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch import nn

MEAN = (0.1307, 0.1307, 0.1307)
STD = (0.3081, 0.3081, 0.3081)
HEIGHT = 28
WIDTH = 28
BEST_MODEL_PATH = 'best_model_v2.pt'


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

# transform the dimension of the image to what the model was trained on.
transform = A.Compose([
    A.Resize(height=HEIGHT, width=WIDTH),
    A.Normalize(mean=MEAN, std=STD),
    ToTensorV2(),
])

# since it is prediction, it won't be trained, so we can use cpu.
device = torch.device("cpu")

model = CustomModel()
model.load_state_dict(torch.load(BEST_MODEL_PATH, weights_only=True, map_location=device))  # load the saved model weights into the CustomModel
model.to(device)
model.eval()


def predict(image):
    img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = transform(image=img)['image']
    img = img.unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img)
        probabilities = torch.softmax(output, dim=1)[0]

    return {str(i): float(probabilities[i]) for i in range(10)}


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload a digit image"),
    outputs=gr.Label(num_top_classes=3, label="Predicted Digit"),
    title="Handwritten Digit Recognition System",
    description="Upload an image of a handwritten digit (0-9) and the model will predict it.",
)

if __name__ == "__main__":
    demo.launch()
