import torch
from transformers import ViTForImageClassification, ViTImageProcessor
from PIL import Image
from torchvision import transforms

device = "cuda" if torch.cuda.is_available() else "cpu"

model = ViTForImageClassification.from_pretrained(
    "/content/vit_lamp_model"
).to(device)
model.eval()

processor = ViTImageProcessor.from_pretrained(
    "/content/vit_lamp_model"
)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=processor.image_mean,
        std=processor.image_std
    )
])

def get_ritual_score(image_path: str) -> float:
    img = Image.open(image_path).convert("RGB")
    img = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(pixel_values=img).logits
        probs = torch.softmax(logits, dim=1)

    # Index 1 = ON
    return round(float(probs[0][1]), 3)
