import os
import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

# ===== 1) Rebuild the exact training architecture =====
class DeepfakeDetector(torch.nn.Module):
    def __init__(self, pretrained=False, dropout=0.4):
        super().__init__()
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = efficientnet_b0(weights=weights)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = torch.nn.Sequential(
            torch.nn.Dropout(p=dropout, inplace=True),
            torch.nn.Linear(in_features, 1)
        )
    def forward(self, x):
        return self.backbone(x).squeeze(1)  # [B,1] -> [B]

# ===== 2) Paths =====
SAVE_DIR = "outputs"  # change if you used a different folder
CKPT = os.path.join(SAVE_DIR, "deepfake_efficientnet_b0_best.pth")
THR_FILE = os.path.join(SAVE_DIR, "deepfake_efficientnet_b0_best_thr.txt")

# ===== 3) Device =====
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===== 4) Load model and threshold =====
model = DeepfakeDetector(pretrained=False, dropout=0.4).to(device)
model.load_state_dict(torch.load(CKPT, map_location=device))
model.eval()

with open(THR_FILE, "r") as f:
    BEST_THR = float(f.read().strip())

# ===== 5) Same preprocessing as validation/test =====
IMG_SIZE = (224, 224)
val_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

@torch.no_grad()
def predict_image(path: str):
    img = Image.open(path).convert("RGB")
    x = val_transform(img).unsqueeze(0).to(device)
    with torch.cuda.amp.autocast(enabled=(device.type=='cuda')):
        logit = model(x)               # [1]
        prob = torch.sigmoid(logit).item()
    label = "real" if prob >= BEST_THR else "fake"
    return {"path": path, "prob_real": prob, "label": label, "threshold": BEST_THR}

def main():
    import sys
    if len(sys.argv) < 2:
        print("Usage: python infer.py <image_path>")
        raise SystemExit
    image_path = sys.argv[1]
    out = predict_image(image_path)
    print(f"Image: {out['path']}")
    print(f"Predicted: {out['label']}")
    print(f"Prob(real): {out['prob_real']:.4f}")
    print(f"Threshold: {out['threshold']:.3f}")

if __name__ == "__main__":
    main()
