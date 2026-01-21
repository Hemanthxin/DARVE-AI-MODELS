import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

device = "cuda" if torch.cuda.is_available() else "cpu"

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

class SiameseNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        backbone = models.resnet18(pretrained=True)
        self.encoder = torch.nn.Sequential(*list(backbone.children())[:-1])
        self.fc = torch.nn.Linear(512, 128)

    def forward_once(self, x):
        x = self.encoder(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

    def forward(self, x1, x2):
        return self.forward_once(x1), self.forward_once(x2)

model = SiameseNet().to(device)
model.eval()  # PoC model

def get_scene_score(img_today: str, img_yesterday: str) -> float:
    img1 = transform(Image.open(img_today).convert("RGB")).unsqueeze(0).to(device)
    img2 = transform(Image.open(img_yesterday).convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        e1, e2 = model(img1, img2)
        score = F.cosine_similarity(e1, e2).item()

    return round(score, 3)
