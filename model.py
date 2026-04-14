import os, json, glob
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.losses import DiceLoss, FocalLoss
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm.notebook import tqdm
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── 1.  CONFIG ────────────────────────────────────────────────────────────────
class CFG:
    # paths (Kaggle default)
    DATA_DIR   = "/kaggle/input/competitions/google-research-identify-contrails-reduce-global-warming"
    TRAIN_DIR  = os.path.join(DATA_DIR, "train")
    VALID_DIR  = os.path.join(DATA_DIR, "validation")
    SAVE_PATH  = "/kaggle/working/contrail_model.pth"
    HIST_PATH  = "/kaggle/working/history.json"

    # model
    ENCODER    = "efficientnet-b3"   # pretrained ImageNet backbone
    IN_CHANS   = 3                   # single Ash-RGB frame (faster, simpler)
    NUM_CLASSES= 1

    # training
    IMAGE_SIZE   = 256
    BATCH_SIZE   = 16
    EPOCHS       = 15
    LR           = 1e-4
    WEIGHT_DECAY = 1e-4
    TRAIN_SIZE   = 4000   # number of train records to use (matches previous run)
    VALID_SIZE   = 500    # number of validation records to use

    # inference
    THRESHOLD  = 0.35                # tuned for sparse contrail pixels

    DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

print(f"[CFG] Device: {CFG.DEVICE}  |  Encoder: {CFG.ENCODER}  |  Epochs: {CFG.EPOCHS}")


# ── 2.  ASH-COLOR HELPER ─────────────────────────────────────────────────────
# Standard meteorological enhancement that makes contrails highly visible.
# Bands are loaded as raw numpy arrays (float32) from each record folder.
#   R = Band15 - Band14  →  clamp to [-4,  2]
#   G = Band14 - Band11  →  clamp to [-4,  5]
#   B = Band14           →  clamp to [243, 303]
# Each channel is then normalised to [0, 1].

BAND_RANGES = {
    "r": (-4.0,  2.0),
    "g": (-4.0,  5.0),
    "b": (243.0, 303.0),
}

def load_band(record_dir: str, band: str, t: int) -> np.ndarray:
    """Load a single timestamp slice from a band file using memory-mapped IO.
    Returns float32 array of shape (H, W) for the given timestamp t."""
    path = os.path.join(record_dir, f"{band}.npy")
    arr = np.load(path, mmap_mode='r')               # lazy, no full read
    return arr[..., t].astype(np.float32)            # (H, W)

def ash_color(record_dir: str, t: int = 4) -> np.ndarray:
    """
    Compute the 3-channel Ash-Color image for timestamp t.
    Returns float32 of shape (H, W, 3) in [0, 1].
    Only loads 3 bands (fast: 3 file reads per sample).
    """
    b11 = load_band(record_dir, "band_11", t)
    b14 = load_band(record_dir, "band_14", t)
    b15 = load_band(record_dir, "band_15", t)

    R = b15 - b14
    G = b14 - b11
    B = b14

    def _norm(x, lo, hi):
        return np.clip((x - lo) / (hi - lo), 0.0, 1.0)

    R = _norm(R, *BAND_RANGES["r"])
    G = _norm(G, *BAND_RANGES["g"])
    B = _norm(B, *BAND_RANGES["b"])

    return np.stack([R, G, B], axis=-1)               # (H, W, 3)


# ── 3.  DATASET ───────────────────────────────────────────────────────────────
class ContrailDataset(Dataset):
    """
    Loads Ash-Color images for timestamps (t-1, t, t+1) and stacks them
    into a 9-channel tensor.  Ground-truth mask = human_pixel_masks.npy.
    """

    def __init__(self, data_dir: str, transform=None):
        # Only keep subdirectories (each record_id is a folder)
        all_paths = glob.glob(os.path.join(data_dir, "*"))
        self.records = sorted([p for p in all_paths if os.path.isdir(p)])
        if len(self.records) == 0:
            raise RuntimeError(
                f"No record folders found in: {data_dir}\n"
                "Make sure the Kaggle dataset is attached and the path is correct."
            )
        # Apply size limit so training matches previous run speed
        if "train" in data_dir and CFG.TRAIN_SIZE:
            self.records = self.records[:CFG.TRAIN_SIZE]
        elif "valid" in data_dir and CFG.VALID_SIZE:
            self.records = self.records[:CFG.VALID_SIZE]
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]

        # --- single Ash image at t=4 (current, labelled timestamp)
        image = ash_color(rec, t=4)                    # (256,256,3) float32

        # --- ground truth mask
        mask_path = os.path.join(rec, "human_pixel_masks.npy")
        mask = np.load(mask_path).astype(np.float32)   # (256,256)
        if mask.ndim == 3:
            mask = (mask.mean(axis=-1) > 0).astype(np.float32)

        # --- augment
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]                 # tensor (3,H,W)
            mask  = augmented["mask"]
        else:
            image = torch.from_numpy(image.transpose(2, 0, 1))
            mask  = torch.from_numpy(mask)

        mask = mask.unsqueeze(0)                       # (1, H, W)
        return image, mask


def get_transforms(train: bool):
    if train:
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(translate_percent=0.05, scale=(0.9, 1.1),
                     rotate=(-15, 15), p=0.4),
            A.RandomBrightnessContrast(brightness_limit=0.2,
                                       contrast_limit=0.2, p=0.4),
            ToTensorV2(),
        ])
    else:
        return A.Compose([ToTensorV2()])


# ── 4.  MODEL ─────────────────────────────────────────────────────────────────
def get_model():
    model = smp.Unet(
        encoder_name   = CFG.ENCODER,
        encoder_weights= "imagenet",
        in_channels    = CFG.IN_CHANS,
        classes        = CFG.NUM_CLASSES,
        activation     = None,             # raw logits; we apply sigmoid manually
    )
    return model.to(CFG.DEVICE)


# ── 5.  LOSS ──────────────────────────────────────────────────────────────────
class CombinedLoss(nn.Module):
    """0.5 × Dice + 0.5 × Focal.  Handles extreme class imbalance well."""
    def __init__(self):
        super().__init__()
        self.dice  = DiceLoss(mode="binary",  from_logits=True, smooth=1.0)
        self.focal = FocalLoss(mode="binary", gamma=2.0)

    def forward(self, logits, targets):
        return 0.5 * self.dice(logits, targets) + 0.5 * self.focal(logits, targets)


# ── 6.  METRICS ───────────────────────────────────────────────────────────────
def dice_score(preds: torch.Tensor, targets: torch.Tensor,
               threshold: float = CFG.THRESHOLD, eps: float = 1e-6) -> float:
    preds   = (torch.sigmoid(preds) > threshold).float()
    inter   = (preds * targets).sum()
    return (2.0 * inter / (preds.sum() + targets.sum() + eps)).item()


# ── 7.  TRAINING LOOP ─────────────────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, total_dice = 0.0, 0.0
    for images, masks in tqdm(loader, desc="Train", leave=False):
        images, masks = images.to(CFG.DEVICE), masks.to(CFG.DEVICE)
        optimizer.zero_grad()
        logits = model(images)
        loss   = criterion(logits, masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        total_dice += dice_score(logits.detach(), masks.detach())
    n = len(loader)
    return total_loss / n, total_dice / n


@torch.no_grad()
def validate(model, loader, criterion):
    model.eval()
    total_loss, total_dice = 0.0, 0.0
    for images, masks in tqdm(loader, desc="Valid", leave=False):
        images, masks = images.to(CFG.DEVICE), masks.to(CFG.DEVICE)
        logits = model(images)
        total_loss += criterion(logits, masks).item()
        total_dice += dice_score(logits, masks)
    n = len(loader)
    return total_loss / n, total_dice / n


def train():
    # ── datasets & loaders
    train_ds = ContrailDataset(CFG.TRAIN_DIR, transform=get_transforms(True))
    valid_ds = ContrailDataset(CFG.VALID_DIR, transform=get_transforms(False))
    print(f"[Data] Train: {len(train_ds)} records | Valid: {len(valid_ds)} records")

    train_loader = DataLoader(train_ds, batch_size=CFG.BATCH_SIZE,
                              shuffle=True,  num_workers=2, pin_memory=True)
    valid_loader = DataLoader(valid_ds, batch_size=CFG.BATCH_SIZE,
                              shuffle=False, num_workers=2, pin_memory=True)

    # ── model, optimiser, scheduler, loss
    model     = get_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG.LR,
                                  weight_decay=CFG.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=CFG.EPOCHS, eta_min=1e-6)
    criterion = CombinedLoss()

    history   = {"train_loss": [], "train_dice": [],
                 "val_loss":   [], "val_dice":   []}
    best_dice = 0.0

    print(f"\n{'Epoch':>6} {'TrainLoss':>10} {'TrainDice':>10} "
          f"{'ValLoss':>10} {'ValDice':>10} {'LR':>10}")
    print("─" * 60)

    for epoch in range(1, CFG.EPOCHS + 1):
        tr_loss, tr_dice = train_one_epoch(model, train_loader, optimizer, criterion)
        vl_loss, vl_dice = validate(model, valid_loader, criterion)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["train_dice"].append(tr_dice)
        history["val_loss"].append(vl_loss)
        history["val_dice"].append(vl_dice)

        lr = scheduler.get_last_lr()[0]
        print(f"{epoch:>6} {tr_loss:>10.4f} {tr_dice:>10.4f} "
              f"{vl_loss:>10.4f} {vl_dice:>10.4f} {lr:>10.2e}")

        if vl_dice > best_dice:
            best_dice = vl_dice
            torch.save({"model_state": model.state_dict(),
                        "epoch":       epoch,
                        "best_dice":   best_dice,
                        "cfg":         {k: str(v) for k, v in vars(CFG).items()
                                        if not k.startswith("_")}},
                       CFG.SAVE_PATH)
            print(f"  ✓ Saved best model  (val Dice = {best_dice:.4f})")

    # save history
    with open(CFG.HIST_PATH, "w") as f:
        json.dump({"history": history, "best_dice": best_dice}, f, indent=2)

    print(f"\n[Done] Best Val Dice = {best_dice:.4f}")
    plot_training_curves(history, best_dice)
    return model, valid_loader


# ── 8.  TRAINING CURVES ───────────────────────────────────────────────────────
def plot_training_curves(history: dict, best_dice: float):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training History", fontsize=14, fontweight="bold")

    ax1.plot(epochs, history["train_loss"], "b-o", ms=4, label="Train")
    ax1.plot(epochs, history["val_loss"],   "r-o", ms=4, label="Val")
    ax1.set_title("Loss (Dice + Focal)")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(epochs, history["train_dice"], "b-o", ms=4, label="Train")
    ax2.plot(epochs, history["val_dice"],   "r-o", ms=4, label="Val")
    ax2.axhline(best_dice, color="green", ls="--",
                label=f"Best: {best_dice:.4f}")
    ax2.set_title("Dice Score")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Dice")
    ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("/kaggle/working/training_curves.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Saved → training_curves.png")


# ── 9.  EVALUATION / INFERENCE ───────────────────────────────────────────────
@torch.no_grad()
def evaluate(model=None, valid_loader=None):
    """
    Load best saved weights, run inference on validation set, compute
    pixel-level metrics, and visualise results.
    Can be run standalone after training by calling evaluate() with no args.
    """
    # ── rebuild loader if not provided
    if valid_loader is None:
        valid_ds = ContrailDataset(CFG.VALID_DIR, transform=get_transforms(False))
        valid_loader = DataLoader(valid_ds, batch_size=CFG.BATCH_SIZE,
                                  shuffle=False, num_workers=2, pin_memory=True)

    # ── load best model weights
    if model is None:
        model = get_model()

    checkpoint = torch.load(CFG.SAVE_PATH, map_location=CFG.DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    print(f"[Eval] Loaded best model from epoch {checkpoint['epoch']}  "
          f"(saved Dice = {checkpoint['best_dice']:.4f})")
    model.eval()

    # ── collect predictions
    all_preds, all_masks, sample_batches = [], [], []
    for i, (images, masks) in enumerate(tqdm(valid_loader, desc="Inference")):
        images = images.to(CFG.DEVICE)
        logits = model(images)
        probs  = torch.sigmoid(logits).cpu()
        preds  = (probs > CFG.THRESHOLD).float()

        all_preds.append(preds.flatten().numpy())
        all_masks.append(masks.flatten().numpy())

        if i < 5:   # store up to 5 batches for visualisation
            sample_batches.append((images.cpu(), masks.cpu(),
                                   probs.cpu(), preds.cpu()))

    all_preds = np.concatenate(all_preds).astype(np.uint8)
    all_masks = np.concatenate(all_masks).astype(np.uint8)

    # ── pixel-level confusion matrix values
    TP = int(((all_preds == 1) & (all_masks == 1)).sum())
    TN = int(((all_preds == 0) & (all_masks == 0)).sum())
    FP = int(((all_preds == 1) & (all_masks == 0)).sum())
    FN = int(((all_preds == 0) & (all_masks == 1)).sum())
    EPS = 1e-6

    metrics = {
        "Accuracy"   : (TP + TN) / (TP + TN + FP + FN + EPS),
        "Precision"  : TP / (TP + FP + EPS),
        "Recall"     : TP / (TP + FN + EPS),
        "F1 / Dice"  : 2 * TP / (2 * TP + FP + FN + EPS),
        "IoU"        : TP / (TP + FP + FN + EPS),
        "Specificity": TN / (TN + FP + EPS),
    }

    # ── print summary
    print("\n" + "=" * 50)
    print("         EVALUATION SUMMARY")
    print("=" * 50)
    for name, val in metrics.items():
        bar = "█" * int(val * 25)
        print(f"  {name:<12} {val:.4f}  {bar}")
    print("=" * 50)
    print(f"  TP: {TP:>12,}   (correct contrail pixels)")
    print(f"  TN: {TN:>12,}   (correct background pixels)")
    print(f"  FP: {FP:>12,}   (false alarms)")
    print(f"  FN: {FN:>12,}   (missed contrails)")
    print("=" * 50)

    # ── plot confusion matrix + metrics
    _plot_confusion_and_metrics(TP, TN, FP, FN, metrics)

    # ── plot sample predictions
    _plot_sample_predictions(sample_batches)

    return metrics


def _plot_confusion_and_metrics(TP, TN, FP, FN, metrics):
    cm = np.array([[TN, FP], [FN, TP]])
    labels  = np.array([["TN", "FP"], ["FN", "TP"]])
    colours = ["#2ecc71", "#e74c3c", "#e67e22", "#3498db"]   # TN FP FN TP

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Model Evaluation — Validation Set (Pixel Level)",
                 fontsize=15, fontweight="bold", y=1.02)

    # confusion matrix
    flat_colours = [colours[0], colours[1], colours[2], colours[3]]
    for idx, (i, j) in enumerate([(0,0),(0,1),(1,0),(1,1)]):
        ax1.add_patch(plt.Rectangle((j, 1-i), 1, 1,
                      color=flat_colours[idx], ec="white", lw=2))
        val = cm[i, j]
        pct = val / cm.sum() * 100
        ax1.text(j+0.5, 1.5-i,
                 f"{labels[i,j]}\n{val:,}\n({pct:.1f}%)",
                 ha="center", va="center",
                 fontsize=12, fontweight="bold", color="white")

    ax1.set_xlim(0, 2); ax1.set_ylim(0, 2)
    ax1.set_xticks([0.5, 1.5])
    ax1.set_xticklabels(["Predicted\nNo Contrail", "Predicted\nContrail"], fontsize=11)
    ax1.set_yticks([0.5, 1.5])
    ax1.set_yticklabels(["Actual\nContrail", "Actual\nNo Contrail"], fontsize=11)
    ax1.set_title("Confusion Matrix", fontsize=13, fontweight="bold", pad=12)
    ax1.tick_params(length=0)

    # metrics bar chart
    names  = list(metrics.keys())
    values = list(metrics.values())
    bar_colors = ["#3498db","#2ecc71","#e67e22","#9b59b6","#1abc9c","#e74c3c"]
    bars = ax2.barh(names, values, color=bar_colors, edgecolor="white", height=0.55)
    for bar, val in zip(bars, values):
        ax2.text(val + 0.005, bar.get_y() + bar.get_height() / 2,
                 f"{val:.4f}", va="center", fontsize=11, fontweight="bold")
    ax2.set_xlim(0, 1.15)
    ax2.set_xlabel("Score", fontsize=12)
    ax2.set_title("Evaluation Metrics", fontsize=13, fontweight="bold", pad=12)
    ax2.axvline(0.5, color="gray", ls="--", alpha=0.5, label="0.5 baseline")
    ax2.grid(axis="x", alpha=0.3)
    ax2.invert_yaxis()

    plt.tight_layout()
    plt.savefig("/kaggle/working/confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Saved → confusion_matrix.png")


def _plot_sample_predictions(sample_batches):
    """Show up to 5 sample prediction comparisons."""
    n = min(5, len(sample_batches))
    fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))
    if n == 1:
        axes = [axes]
    fig.suptitle("Validation — Ground Truth vs Prediction",
                 fontsize=14, fontweight="bold")

    for row, (images, masks, probs, preds) in enumerate(sample_batches[:n]):
        img = images[0]          # (9, H, W) – use middle Ash frame (channels 3-5)
        ash = img[0:3].permute(1, 2, 0).numpy()   # (H, W, 3) – ash color
        gt  = masks[0, 0].numpy()                  # (H, W)
        pr  = probs[0, 0].numpy()                  # (H, W) probability map

        ax_img, ax_gt, ax_pr = axes[row]

        ax_img.imshow(ash)
        ax_img.set_title("Input (Ash RGB, t=0)")
        ax_img.axis("off")

        ax_gt.imshow(ash, alpha=0.7)
        ax_gt.imshow(gt,  cmap="Reds", alpha=0.5, vmin=0, vmax=1)
        ax_gt.set_title("Ground Truth")
        ax_gt.axis("off")

        ax_pr.imshow(ash, alpha=0.7)
        ax_pr.imshow(pr,  cmap="Blues", alpha=0.5, vmin=0, vmax=1)
        ax_pr.set_title(f"Prediction (thr={CFG.THRESHOLD})")
        ax_pr.axis("off")

    plt.tight_layout()
    plt.savefig("/kaggle/working/predictions.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Saved → predictions.png")


# ── 10.  ENTRY POINT ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Run full training then evaluation
    print("=" * 60)
    print("  CONTRAIL DETECTION — Training Pipeline")
    print(f"  Encoder : {CFG.ENCODER}")
    print(f"  Device  : {CFG.DEVICE}")
    print(f"  Epochs  : {CFG.EPOCHS}  |  Batch: {CFG.BATCH_SIZE}")
    print(f"  Loss    : 0.5×Dice + 0.5×Focal")
    print("=" * 60 + "\n")

    trained_model, val_loader = train()
    evaluate(trained_model, val_loader)
