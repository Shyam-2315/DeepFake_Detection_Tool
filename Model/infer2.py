import os
import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

# Optional: validate file format more reliably
try:
    import filetype
    FILETYPE_AVAILABLE = True
except ImportError:
    FILETYPE_AVAILABLE = False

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

# ===== 5) Preprocessing as validation/test =====
IMG_SIZE = (224, 224)
val_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def robust_image_open(path):
    if FILETYPE_AVAILABLE:
        kind = filetype.guess(path)
        if kind is None or kind.mime.split('/')[0] != "image":
            raise ValueError(f"File '{path}' is not a supported image format.")
    try:
        img = Image.open(path).convert("RGB")
    except Exception as e:
        raise ValueError(f"Error loading image '{path}': {e}")
    return img

@torch.no_grad()
def predict_image(path: str):
    img = robust_image_open(path)
    x = val_transform(img).unsqueeze(0).to(device)
    with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
        logit = model(x)
        prob = torch.sigmoid(logit).item()
    label = "real" if prob >= BEST_THR else "fake"
    return {"path": path, "prob_real": prob, "label": label, "threshold": BEST_THR}

def get_image_files(input_path):
    exts = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.gif', '*.tiff']
    if os.path.isdir(input_path):
        import glob
        files = []
        for ext in exts:
            files.extend(glob.glob(os.path.join(input_path, ext)))
        return files
    else:
        return [input_path]

def main():
    import sys
    if len(sys.argv) < 2:
        print("Usage: python infer.py <image_path or folder>")
        raise SystemExit
    input_path = sys.argv[1]
    image_files = get_image_files(input_path)
    if not image_files:
        print("No valid image files found.")
        raise SystemExit
    for img_path in image_files:
        try:
            out = predict_image(img_path)
            print(f"Image: {out['path']}")
            print(f"Predicted: {out['label']}")
            print(f"Prob(real): {out['prob_real']:.4f}")
            print(f"Threshold: {out['threshold']:.3f}\n")
        except Exception as e:
            print(f"Failed to process {img_path}: {e}\n")

if __name__ == "__main__":
    main()
