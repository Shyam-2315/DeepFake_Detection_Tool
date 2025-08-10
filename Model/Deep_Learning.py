import os
import random
import time
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

# =========================
# Reproducibility
# =========================
def set_seed(seed=42, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True

# =========================
# Utility: Force RGB in place
# =========================
def force_all_images_to_rgb_pil(base_path, splits=('train','val','test'), labels=('real','fake')):
    for split in splits:
        for label in labels:
            folder_path = os.path.join(base_path, split, label)
            if not os.path.isdir(folder_path):
                print("Skipping missing:", folder_path)
                continue
            for fname in os.listdir(folder_path):
                fpath = os.path.join(folder_path, fname)
                try:
                    with Image.open(fpath) as img:
                        rgb = img.convert('RGB')
                        rgb.save(fpath)
                except Exception as e:
                    print("Skip/failed:", fpath, e)

# =========================
# Model
# =========================
class DeepfakeDetector(nn.Module):
    def __init__(self, pretrained=True, dropout=0.3):
        super().__init__()
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = efficientnet_b0(weights=weights)
        in_features = self.backbone.classifier[1].in_features  # EfficientNet-B0 classifier head
        # Replace classifier: Dropout + Linear(1) for binary logits
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, 1)
        )

    def forward(self, x):
        return self.backbone(x).squeeze(1)  # [B, 1] -> [B]

# =========================
# EMA (Exponential Moving Average) of weights
# =========================
class ModelEMA:
    def __init__(self, model, decay=0.999):
        self.ema = deepcopy_model(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.copy_(v * d + msd[k] * (1.0 - d))

def deepcopy_model(model):
    import copy
    ema = copy.deepcopy(model)
    return ema

# =========================
# Data transforms
# =========================
def build_transforms(img_size=(224,224), use_randaugment=False):
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
    train_list = [
        transforms.Resize(img_size),
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply([
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)
        ], p=0.8),
        transforms.RandomAffine(degrees=15, translate=(0.1,0.1), scale=(0.95,1.05), shear=5),
        transforms.ToTensor(),
        normalize
    ]
    if use_randaugment:
        try:
            from torchvision.transforms import RandAugment
            train_list.insert(2, RandAugment(num_ops=2, magnitude=7))
        except Exception as e:
            print("RandAugment not available, continuing without it.", e)

    train_transform = transforms.Compose(train_list)
    test_val_transform = transforms.Compose([
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        normalize
    ])
    return train_transform, test_val_transform

# =========================
# Helpers for imbalance
# =========================
def build_sampler(dataset):
    # dataset.samples -> list of (path, class_idx)
    targets = [s[1] for s in dataset.samples]
    class_sample_count = np.bincount(targets)
    if len(class_sample_count) < 2:
        return None  # single-class? shouldn't happen
    weight_per_class = 1.0 / (class_sample_count + 1e-6)
    samples_weight = np.array([weight_per_class[t] for t in targets])
    samples_weight = torch.DoubleTensor(samples_weight)
    sampler = WeightedRandomSampler(samples_weight, num_samples=len(samples_weight), replacement=True)
    return sampler

# =========================
# Train / Validate / Test
# =========================
def train_one_epoch(model, loader, criterion, optimizer, scaler, device, max_grad_norm=2.0, ema=None):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for data, target in loader:
        data = data.to(device, non_blocking=True)
        target = target.float().to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=True):
            logits = model(data)  # shape [B]
            loss = criterion(logits, target)

        scaler.scale(loss).backward()
        # Gradient clipping
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
        scaler.step(optimizer)
        scaler.update()

        if ema is not None:
            ema.update(model)

        running_loss += loss.item() * data.size(0)

        preds = (torch.sigmoid(logits) > 0.5).long()
        correct += (preds == target.long()).sum().item()
        total += target.size(0)

    avg_loss = running_loss / total
    acc = 100.0 * correct / total if total > 0 else 0.0
    return avg_loss, acc

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    losses = 0.0
    total = 0
    correct = 0

    all_logits = []
    all_targets = []

    for data, target in loader:
        data = data.to(device, non_blocking=True)
        target = target.float().to(device, non_blocking=True)
        logits = model(data)
        loss = criterion(logits, target)
        losses += loss.item() * data.size(0)
        total += target.size(0)

        all_logits.append(logits.detach().cpu())
        all_targets.append(target.detach().cpu())

        preds = (torch.sigmoid(logits) > 0.5).long()
        correct += (preds == target.long()).sum().item()

    avg_loss = losses / total if total > 0 else 0.0
    acc = 100.0 * correct / total if total > 0 else 0.0

    all_logits = torch.cat(all_logits).numpy()
    all_targets = torch.cat(all_targets).numpy()
    probs = 1 / (1 + np.exp(-all_logits))
    try:
        auc = roc_auc_score(all_targets, probs)
    except Exception:
        auc = float('nan')

    return avg_loss, acc, auc, probs, all_targets

def find_optimal_threshold(y_true, y_prob):
    # Youden’s J: maximize TPR - FPR
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_scores = tpr - fpr
    j_best_idx = np.argmax(j_scores)
    return thresholds[j_best_idx] if thresholds.size > 0 else 0.5

# =========================
# Main
# =========================
def main():
    # -------- Config --------
    cfg = {
        "base_path": "C:/Projects/SIH_2025/DATA_Splits",
        "img_size": (224, 224),
        "batch_size": 32,
        "num_workers": 2,  # set 0 on Windows if you see issues
        "epochs": 9,
        "warmup_epochs": 2,
        "lr": 3e-4,
        "weight_decay": 1e-4,
        "label_smoothing": 0.05,
        "patience": 5,  # early stop on val AUC
        "use_pretrained": True,
        "use_randaugment": False,
        "use_ema": True,
        "ema_decay": 0.999,
        "seed": 42,
        "deterministic": False,
        "save_dir": "outputs",
        "model_name": "deepfake_efficientnet_b0",
        "export_onnx": True
    }

    os.makedirs(cfg["save_dir"], exist_ok=True)
    with open(os.path.join(cfg["save_dir"], "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    set_seed(cfg["seed"], cfg["deterministic"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA version: {torch.version.cuda}")
    else:
        print("No GPU detected, using CPU.")

    # -------- Ensure RGB --------
    force_all_images_to_rgb_pil(cfg["base_path"])

    # -------- Data --------
    train_transform, test_val_transform = build_transforms(cfg["img_size"], use_randaugment=cfg["use_randaugment"])

    train_dir = os.path.join(cfg["base_path"], "train")
    val_dir = os.path.join(cfg["base_path"], "val")
    test_dir = os.path.join(cfg["base_path"], "test")

    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(val_dir, transform=test_val_transform)
    test_dataset = datasets.ImageFolder(test_dir, transform=test_val_transform)

    # Class names check
    print("Classes:", train_dataset.classes)
    # Balanced sampler for train
    sampler = build_sampler(train_dataset)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["batch_size"],
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=cfg["num_workers"],
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=cfg["num_workers"],
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=cfg["num_workers"],
        pin_memory=True
    )

    # Sanity check batch
    xb, yb = next(iter(train_loader))
    print("Train batch shape:", xb.shape, "Targets shape:", yb.shape)

    # -------- Model --------
    model = DeepfakeDetector(pretrained=cfg["use_pretrained"], dropout=0.4).to(device)

    # Freeze backbone for warmup epochs, then unfreeze
    for p in model.backbone.features.parameters():
        p.requires_grad = False

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable (initially frozen) parameters: {trainable_params:,}")

    # -------- Optimizer & Scheduler --------
    optimizer = optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    # Cosine schedule with warmup
    def cosine_lr_schedule(it, max_it, base_lr, warmup_it):
        if it < warmup_it:
            return (it + 1) / max(1, warmup_it)
        progress = (it - warmup_it) / max(1, max_it - warmup_it)
        return 0.5 * (1.0 + np.cos(np.pi * progress))

    # Will manually adjust LR each step based on schedule
    # Label smoothing BCE with logits
    class BCEWithLogitsLossSmooth(nn.Module):
        def __init__(self, smoothing=0.0, pos_weight=None):
            super().__init__()
            self.smoothing = smoothing
            self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction='mean')

        def forward(self, logits, targets):
            # targets in {0,1}; smooth them: t' = t*(1-s)+0.5*s
            if self.smoothing > 0:
                targets = targets * (1 - self.smoothing) + 0.5 * self.smoothing
            return self.bce(logits, targets)

    # Optional pos_weight based on class imbalance
    # Compute from train set
    targets = np.array([t for _, t in train_dataset.samples])
    num_pos = (targets == 1).sum()
    num_neg = (targets == 0).sum()
    pos_weight = None
    if num_pos > 0 and num_neg > 0:
        pos_weight = torch.tensor([num_neg / max(1.0, num_pos)], device=device)
        print(f"pos_weight for BCE: {pos_weight.item():.4f}")

    criterion = BCEWithLogitsLossSmooth(smoothing=cfg["label_smoothing"], pos_weight=pos_weight)

    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == 'cuda'))

    ema = ModelEMA(model, decay=cfg["ema_decay"]) if cfg["use_ema"] else None

    # -------- Training Loop --------
    best_val_auc = -1.0
    best_epoch = -1
    patience_counter = 0
    global_step = 0
    max_steps = cfg["epochs"] * len(train_loader)
    warmup_steps = cfg["warmup_epochs"] * len(train_loader)

    print("Starting training...")
    for epoch in range(cfg["epochs"]):
        t0 = time.time()
        # Unfreeze after warmup epochs
        if epoch == cfg["warmup_epochs"]:
            for p in model.backbone.features.parameters():
                p.requires_grad = True
            # Re-init optimizer so weight decay applies to whole model
            optimizer = optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
            print("Backbone unfrozen for fine-tuning.")

        # One epoch training
        model.train()
        for it, (data, target) in enumerate(train_loader):
            # Update LR via cosine schedule
            lr_mult = cosine_lr_schedule(global_step, max_steps, cfg["lr"], warmup_steps)
            for pg in optimizer.param_groups:
                pg['lr'] = cfg["lr"] * lr_mult

            optimizer.zero_grad(set_to_none=True)

            data = data.to(device, non_blocking=True)
            target = target.float().to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
                logits = model(data)
                loss = criterion(logits, target)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

            if ema is not None:
                ema.update(model)

            global_step += 1

            if it % 20 == 0:
                with torch.no_grad():
                    preds = (torch.sigmoid(logits) > 0.5).long()
                    batch_acc = (preds == target.long()).float().mean().item() * 100.0
                print(f"Epoch {epoch+1}/{cfg['epochs']} | Iter {it}/{len(train_loader)} | "
                      f"LR {optimizer.param_groups[0]['lr']:.6f} | "
                      f"Loss {loss.item():.4f} | Acc {batch_acc:.2f}%")

        # Evaluate on val with EMA if available
        eval_model = ema.ema if ema is not None else model
        val_loss, val_acc, val_auc, val_probs, val_targets = evaluate(eval_model, val_loader, criterion, device)

        # Choose best threshold from val
        best_thr = find_optimal_threshold(val_targets, val_probs)

        t1 = time.time()
        print(f"Epoch {epoch+1} done in {t1 - t0:.1f}s | "
              f"Val Loss {val_loss:.4f} | Val Acc {val_acc:.2f}% | Val AUC {val_auc:.4f} | Thr* {best_thr:.3f}")

        # Save best by AUC
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch
            patience_counter = 0
            torch.save(eval_model.state_dict(), os.path.join(cfg["save_dir"], f"{cfg['model_name']}_best.pth"))
            with open(os.path.join(cfg["save_dir"], f"{cfg['model_name']}_best_thr.txt"), "w") as f:
                f.write(str(float(best_thr)))
            print("Model checkpointed (best by AUC).")
        else:
            patience_counter += 1
            if patience_counter >= cfg["patience"]:
                print(f"Early stopping triggered at epoch {epoch+1}. Best epoch: {best_epoch+1} with AUC {best_val_auc:.4f}.")
                break

    # -------- Load best and Test --------
    best_weights = torch.load(os.path.join(cfg["save_dir"], f"{cfg['model_name']}_best.pth"), map_location=device)
    model.load_state_dict(best_weights)  # load into main model for export
    with open(os.path.join(cfg["save_dir"], f"{cfg['model_name']}_best_thr.txt"), "r") as f:
        best_thr = float(f.read().strip())

    test_loss, test_acc, test_auc, test_probs, test_targets = evaluate(model, test_loader, criterion, device)
    test_preds = (test_probs >= best_thr).astype(int)

    print("\n=== TEST RESULTS ===")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Acc: {test_acc:.2f}%")
    print(f"Test AUC: {test_auc:.4f}")
    print("\nClassification Report (thr from val):")
    print(classification_report(test_targets, test_preds, target_names=['fake','real'], digits=4))
    print("Confusion Matrix:")
    print(confusion_matrix(test_targets, test_preds))

    # -------- Save final TorchScript and ONNX --------
    torch.save(model.state_dict(), os.path.join(cfg["save_dir"], f"{cfg['model_name']}_final_state.pth"))
    torch.save(model, os.path.join(cfg["save_dir"], f"{cfg['model_name']}_final_full.pth"))
    print(f"Model saved to {cfg['save_dir']}")

    if cfg["export_onnx"]:
        model.eval()
        dummy = torch.randn(1, 3, cfg["img_size"][0], cfg["img_size"][1], device=device)
        onnx_path = os.path.join(cfg["save_dir"], f"{cfg['model_name']}.onnx")
        torch.onnx.export(
            model, dummy, onnx_path,
            export_params=True, opset_version=12,
            input_names=['input'], output_names=['logits'],
            dynamic_axes={'input': {0: 'batch'}, 'logits': {0: 'batch'}}
        )
        print(f"Exported ONNX to {onnx_path}")

if __name__ == "__main__":
    main()
