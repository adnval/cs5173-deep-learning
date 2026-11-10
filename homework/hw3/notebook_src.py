# %% [markdown]
# # HW3: Retina Blood Vessel Segmentation with U-Net (PyTorch)
# U-Net is written from scratch below (no pre-defined U-Net). Run top to bottom. `test_model(...)`
# at the end loads the saved weights and predicts the test set.

# %% [markdown]
# ## Importing Libraries and Configuration

# %%
import os, glob, time, copy, warnings
import numpy as np, pandas as pd
import cv2
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
warnings.filterwarnings("ignore")

SEED = 67
if torch.cuda.is_available():
    device = torch.device("cuda")      # NVIDIA GPU
elif torch.backends.mps.is_available():
    device = torch.device("mps")       # Apple-silicon GPU
else:
    device = torch.device("cpu")
ON_GPU = device.type in ("cuda", "mps")
# A GPU trains longer and wider U-Nets; the CPU settings keep the full run to about an hour.
NUM_EPOCHS = 100 if ON_GPU else 40      # epochs per model
CROPS_PER_IMAGE = 8 if ON_GPU else 2    # random 256x256 crops drawn from each training image per epoch
if os.environ.get("HW3_QUICK"):         # quick sanity check of the whole notebook (not for the report)
    NUM_EPOCHS, CROPS_PER_IMAGE = 2, 1
BASE_CHANNELS = 32 if ON_GPU else 16    # channels in the first U-Net block, doubled after every pooling
CROP_SIZE = 256
BATCH_SIZE = 8
LR = 1e-3                # default learning rate (Adam); other LRs are compared later
THRESHOLD = 0.5          # probability -> binary vessel mask
use_amp = device.type == "cuda"   # mixed precision on NVIDIA GPUs only
torch.backends.cudnn.benchmark = use_amp
torch.manual_seed(SEED); np.random.seed(SEED)
print(device, "| epochs", NUM_EPOCHS, "| crops/image", CROPS_PER_IMAGE, "| base channels", BASE_CHANNELS)

# %% [markdown]
# ## Loading the Dataset
# Images and masks are read either from `train.csv`/`test.csv` (image and mask paths) or from the
# `train/image`, `train/mask`, `test/image`, `test/mask` folders of the course zip. The test masks are
# only used to score the models.

# %%
SEARCH_ROOTS = [os.environ["HW3_DATA_DIR"]] if os.environ.get("HW3_DATA_DIR") else ["data", "/kaggle/input"]

def list_inputs():
    # used in error messages: shows which folders are available
    return sorted({os.path.dirname(f) for r in SEARCH_ROOTS for f in glob.glob(f"{r}/**/*", recursive=True)})[:30]

def find_data():
    """Returns (DATA_DIR, CSV_DIR). CSV_DIR is None for the course-zip layout (train/image, train/mask, ...)."""
    for root in SEARCH_ROOTS:
        hits = sorted(glob.glob(f"{root}/**/train/image", recursive=True))
        if hits:
            return os.path.dirname(os.path.dirname(hits[0])), None
    for root in SEARCH_ROOTS:
        for csv in sorted(glob.glob(f"{root}/**/train.csv", recursive=True)):
            first_image = pd.read_csv(csv)["image_path"].iloc[0]
            # the images can live in a different folder than the CSV files
            for base in [os.path.dirname(csv)] + sorted(glob.glob(f"{root}/**/", recursive=True)):
                if os.path.exists(os.path.join(base, first_image)):
                    return base.rstrip("/"), os.path.dirname(csv)
    raise FileNotFoundError(f"No retina images found. Folders searched: {list_inputs()}")

DATA_DIR, CSV_DIR = find_data()

def find_test_mask_dir():
    # test masks (only in the course zip), used for scoring only
    if os.environ.get("HW3_TEST_MASK_DIR"):
        return os.environ["HW3_TEST_MASK_DIR"]
    hits = [h for r in SEARCH_ROOTS for h in sorted(glob.glob(f"{r}/**/test/mask", recursive=True))]
    return hits[0] if hits else None

TEST_MASK_DIR = find_test_mask_dir()
print("images:", DATA_DIR, "| csv:", CSV_DIR, "| test masks:", TEST_MASK_DIR)

def split_paths(split):
    # returns ids, image paths, mask paths (None if the split has no masks)
    csv_path = f"{CSV_DIR}/{split}.csv" if CSV_DIR else None
    if csv_path and os.path.exists(csv_path):
        df = pd.read_csv(csv_path).sort_values("Id")
        ids, image_paths = df["Id"].values, [f"{DATA_DIR}/{p}" for p in df["image_path"]]
        masks = [f"{DATA_DIR}/{m}" for m in df["mask_path"]] if "mask_path" in df else None
    else:
        ids = sorted(int(os.path.splitext(f)[0]) for f in os.listdir(f"{DATA_DIR}/{split}/image") if f.endswith(".png"))
        image_paths = [f"{DATA_DIR}/{split}/image/{i}.png" for i in ids]
        mask_dir = f"{DATA_DIR}/{split}/mask"
        masks = [f"{mask_dir}/{i}.png" for i in ids] if os.path.isdir(mask_dir) else None
    if masks is None and split == "test" and TEST_MASK_DIR:
        masks = [f"{TEST_MASK_DIR}/{i}.png" for i in ids]
    return np.array(ids), image_paths, masks

def read_image(path, flag=cv2.IMREAD_COLOR):
    image = cv2.imread(path, flag)
    if image is None:
        raise FileNotFoundError(f"Could not read {path}. Folders available: {list_inputs()}")
    return image

def load_split(split):
    ids, image_paths, mask_paths = split_paths(split)
    images = np.stack([cv2.cvtColor(read_image(p), cv2.COLOR_BGR2RGB) for p in image_paths])
    masks = np.stack([read_image(p, cv2.IMREAD_GRAYSCALE) for p in mask_paths]) if mask_paths else None
    return np.array(ids), images, masks

train_ids, train_images, train_masks_raw = load_split("train")
test_ids, test_images, test_masks_raw = load_split("test")
print("train:", train_images.shape, train_masks_raw.shape)
print("test:", test_images.shape, None if test_masks_raw is None else test_masks_raw.shape)

# %% [markdown]
# ## Data Analysis

# %%
print(f"Data Samples: {len(train_images)} train + {len(test_images)} test = {len(train_images) + len(test_images)}")
print(f"Image shapes: {set(im.shape for im in np.concatenate([train_images, test_images]))}")
print(f"Mask shapes: {set(m.shape for m in train_masks_raw)}")

# %%
print(f"Image pixel range: min={train_images.min()}, max={train_images.max()}")
print(f"Mask pixel range: min={train_masks_raw.min()}, max={train_masks_raw.max()}, unique values={len(np.unique(train_masks_raw))}")

# %%
missing_masks = [p for p in split_paths("train")[2] if not os.path.exists(p)]
print(f"Missing masks: {len(missing_masks)} | unreadable images: {sum(im is None for im in train_images)}")
# masks are anti-aliased (0-255), so threshold at 127 to make them binary
train_masks = (train_masks_raw > 127).astype(np.float32)
print(f"Vessel pixels: {train_masks.mean():.4f} of all pixels (class imbalance)")

# %%
fig, axes = plt.subplots(2, 4, figsize=(12, 6))
for col, i in enumerate([0, 1, 2, 3]):
    axes[0, col].imshow(train_images[i]); axes[0, col].set_title(f"image {train_ids[i]}")
    axes[1, col].imshow(train_masks[i], cmap="gray"); axes[1, col].set_title(f"mask {train_ids[i]}")
    axes[0, col].axis("off"); axes[1, col].axis("off")
plt.tight_layout(); plt.savefig("data_examples.png", dpi=150); plt.show()

# %% [markdown]
# ## Splitting the Data into Training, Validation and Test Sets
# The 80 labelled training images are split 80/20 into train/validation. The provided 20 test images
# are the test set (the same images used on Kaggle), so every model is compared on the same test set.

# %%
train_idx, val_idx = train_test_split(np.arange(len(train_images)), test_size=0.2, random_state=SEED)
print("train/val/test:", len(train_idx), len(val_idx), len(test_images))

# %% [markdown]
# ## Pre-processing: Scaling, Normalization and Data Augmentation

# %%
# Per-channel mean/std from the training split only (no leakage from validation/test)
CHANNEL_MEAN = train_images[train_idx].reshape(-1, 3).mean(0) / 255.0
CHANNEL_STD = train_images[train_idx].reshape(-1, 3).std(0) / 255.0
print("mean:", CHANNEL_MEAN.round(4), "std:", CHANNEL_STD.round(4))

def to_tensor(images):
    x = images.astype(np.float32) / 255.0
    x = (x - CHANNEL_MEAN) / CHANNEL_STD
    return torch.tensor(x, dtype=torch.float32).permute(0, 3, 1, 2)

X_all = to_tensor(train_images)
Y_all = torch.tensor(train_masks).unsqueeze(1)
# training data lives on the GPU (if any) so crops are cut there; 64 images x 512x512 is small
X_train, Y_train = X_all[train_idx].to(device), Y_all[train_idx].to(device)
X_val, Y_val = X_all[val_idx], Y_all[val_idx]
X_test = to_tensor(test_images)
Y_test = torch.tensor((test_masks_raw > 127).astype(np.float32)).unsqueeze(1) if test_masks_raw is not None else None

def random_crop_batch(X, Y, n_crops, size=CROP_SIZE):
    # random crops + random flips / 90-degree rotations (vessels have no fixed orientation)
    idx = torch.randint(len(X), (n_crops,))
    tops = torch.randint(X.shape[2] - size + 1, (n_crops,))
    lefts = torch.randint(X.shape[3] - size + 1, (n_crops,))
    xs, ys = [], []
    for i, t, l in zip(idx, tops, lefts):
        x, y = X[i, :, t:t + size, l:l + size], Y[i, :, t:t + size, l:l + size]
        if torch.rand(1) < 0.5: x, y = x.flip(2), y.flip(2)
        if torch.rand(1) < 0.5: x, y = x.flip(1), y.flip(1)
        k = int(torch.randint(4, (1,)))
        xs.append(torch.rot90(x, k, (1, 2))); ys.append(torch.rot90(y, k, (1, 2)))
    return torch.stack(xs), torch.stack(ys)

# %% [markdown]
# ## Model Definitions (U-Net with 2, 3 and 4 blocks, with and without BatchNorm)
# Each encoder block = two 3x3 conv + (BatchNorm) + ReLU, then 2x2 max-pool. The decoder uses a
# 2x2 transposed conv (up-conv), concatenates the skip connection, then two 3x3 convs. A final 1x1
# conv gives one vessel logit per pixel. Padding=1 keeps sizes, so no cropping is needed.

# %%
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, batch_norm=True):
        super().__init__()
        layers = []
        for c_in in (in_channels, out_channels):
            layers.append(nn.Conv2d(c_in, out_channels, 3, padding=1, bias=not batch_norm))
            if batch_norm:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)

class UNet(nn.Module):
    def __init__(self, num_blocks=3, base_channels=BASE_CHANNELS, batch_norm=True, in_channels=3):
        super().__init__()
        channels = [base_channels * 2 ** i for i in range(num_blocks + 1)]  # e.g. 16, 32, 64, 128
        self.encoders = nn.ModuleList([DoubleConv(in_channels if i == 0 else channels[i - 1], channels[i], batch_norm)
                                       for i in range(num_blocks)])
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(channels[num_blocks - 1], channels[num_blocks], batch_norm)
        self.upconvs = nn.ModuleList([nn.ConvTranspose2d(channels[i + 1], channels[i], 2, stride=2)
                                      for i in reversed(range(num_blocks))])
        self.decoders = nn.ModuleList([DoubleConv(channels[i] * 2, channels[i], batch_norm)
                                       for i in reversed(range(num_blocks))])
        self.head = nn.Conv2d(channels[0], 1, 1)

    def forward(self, x):
        skips = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)          # saved for the skip connection
            x = self.pool(x)
        x = self.bottleneck(x)
        for upconv, decoder in zip(self.upconvs, self.decoders):
            x = upconv(x)
            x = decoder(torch.cat([x, skips.pop()], dim=1))  # copy (skip) and concatenate
        return self.head(x)          # logits; sigmoid gives vessel probability

MODEL_BUILDERS = {
    f"U-Net {b} blocks{'' if bn else ' (no BN)'}": (lambda b=b, bn=bn: UNet(num_blocks=b, batch_norm=bn))
    for b in (2, 3, 4) for bn in (True, False)
}
for name, build in MODEL_BUILDERS.items():
    print(f"{name}: {sum(p.numel() for p in build().parameters()):,} parameters")

# %% [markdown]
# ## Loss, Metrics and Training Function (BCE + Dice loss, Adam optimizer)

# %%
def dice_loss(logits, targets, eps=1.0):
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum((1, 2, 3))
    return 1 - ((2 * inter + eps) / (probs.sum((1, 2, 3)) + targets.sum((1, 2, 3)) + eps)).mean()

def bce_dice_loss(logits, targets):
    return F.binary_cross_entropy_with_logits(logits, targets) + dice_loss(logits, targets)

def dice_iou(pred, target, eps=1e-7):
    # per-image Dice and IoU on binary masks, averaged over images
    pred, target = pred.flatten(1), target.flatten(1)
    inter = (pred * target).sum(1)
    total = pred.sum(1) + target.sum(1)
    dice = (2 * inter + eps) / (total + eps)
    iou = (inter + eps) / (total - inter + eps)
    return dice.mean().item(), iou.mean().item()

def predict_probs(model, X, batch_size=4):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            with torch.autocast(device_type="cuda" if use_amp else "cpu", enabled=use_amp):
                logits = model(X[i:i + batch_size].to(device))
            out.append(torch.sigmoid(logits.float()).cpu())
    return torch.cat(out)

def evaluate(model, X, Y):
    probs = predict_probs(model, X)
    loss = bce_dice_loss(torch.logit(probs.clamp(1e-6, 1 - 1e-6)), Y).item()
    dice, iou = dice_iou((probs > THRESHOLD).float(), Y)
    return loss, dice, iou, probs

def train_model(model_name, lr=LR, num_epochs=NUM_EPOCHS, log_dir="screenshots"):
    torch.manual_seed(SEED)
    model = MODEL_BUILDERS[model_name]().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    steps_per_epoch = len(X_train) * CROPS_PER_IMAGE // BATCH_SIZE
    grad_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = {"train_loss": [], "train_dice": [], "val_loss": [], "val_dice": []}
    best_val_dice, best_weights, log_lines, start = -1, None, [], time.time()
    for epoch in range(num_epochs):
        model.train()
        running_loss, running_dice = 0.0, 0.0
        for _ in range(steps_per_epoch):
            xb, yb = random_crop_batch(X_train, Y_train, BATCH_SIZE)
            xb, yb = xb.to(device), yb.to(device)
            with torch.autocast(device_type="cuda" if use_amp else "cpu", enabled=use_amp):
                logits = model(xb).float()
            loss = bce_dice_loss(logits, yb)
            optimizer.zero_grad()
            grad_scaler.scale(loss).backward(); grad_scaler.step(optimizer); grad_scaler.update()
            running_loss += loss.item()
            running_dice += dice_iou((logits.detach() > 0).float().cpu(), yb.cpu())[0]
        scheduler.step()
        val_loss, val_dice, val_iou, _ = evaluate(model, X_val, Y_val)
        history["train_loss"].append(running_loss / steps_per_epoch)
        history["train_dice"].append(running_dice / steps_per_epoch)
        history["val_loss"].append(val_loss); history["val_dice"].append(val_dice)
        if val_dice > best_val_dice:  # keep the best epoch by validation Dice
            best_val_dice, best_weights = val_dice, copy.deepcopy(model.state_dict())
        line = (f"{model_name} | lr {lr} | epoch {epoch + 1:2d}/{num_epochs} | train loss {history['train_loss'][-1]:.4f} "
                f"dice {history['train_dice'][-1]:.4f} | val loss {val_loss:.4f} dice {val_dice:.4f} iou {val_iou:.4f}")
        log_lines.append(line)
        if epoch % 5 == 4 or epoch == num_epochs - 1:
            print(line)

    model.load_state_dict(best_weights)
    result = {"model_name": model_name, "lr": lr, "history": history, "weights": best_weights,
              "best_val_dice": best_val_dice, "time": time.time() - start,
              "params": sum(p.numel() for p in model.parameters())}
    if Y_test is not None:
        _, result["test_dice"], result["test_iou"], result["test_probs"] = evaluate(model, X_test, Y_test)
        log_lines.append(f"TEST {model_name} | lr {lr} | dice {result['test_dice']:.4f} iou {result['test_iou']:.4f}")
    else:
        result["test_dice"] = result["test_iou"] = float("nan")  # no test masks attached
    print(f"done in {result['time']:.0f}s | best val dice {best_val_dice:.4f} | test dice {result.get('test_dice', float('nan')):.4f}"
          f" iou {result.get('test_iou', float('nan')):.4f}")
    save_log_screenshot(log_lines, f"{log_dir}/{model_name.replace(' ', '_').replace('(', '').replace(')', '')}_lr{lr}.png")
    return result

def save_log_screenshot(lines, path):
    # renders the training/testing log as an image for the "screenshots" folder
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig = plt.figure(figsize=(13, 0.2 * len(lines) + 0.4))
    fig.text(0.01, 0.99, "\n".join(lines), family="monospace", fontsize=8, va="top")
    plt.savefig(path, dpi=110); plt.close(fig)

# %% [markdown]
# ## Training All Models (2/3/4 blocks, with and without BatchNorm)

# %%
results = {}
for model_name in MODEL_BUILDERS:
    results[(model_name, LR)] = train_model(model_name)

# %% [markdown]
# ## Learning Rate Comparison
# The best architecture by validation Dice is retrained with a larger and a smaller learning rate.

# %%
best_arch = max(MODEL_BUILDERS, key=lambda m: results[(m, LR)]["best_val_dice"])
print("best architecture by validation Dice:", best_arch)
for lr in (1e-2, 1e-4):
    results[(best_arch, lr)] = train_model(best_arch, lr=lr)

# %% [markdown]
# ## Model Selection Tables

# %%
pd.set_option("display.float_format", "{:.4f}".format)
if Y_test is None:
    print("No test masks found, so test Dice/IoU are NaN. Attach the Canvas zip (test/mask) to fill these tables.")
rows = []
for b in (2, 3, 4):
    with_bn, without_bn = results[(f"U-Net {b} blocks", LR)], results[(f"U-Net {b} blocks (no BN)", LR)]
    rows.append({"Model": f"U-Net {b} blocks",
                 "Dice (BN)": with_bn["test_dice"], "IoU (BN)": with_bn["test_iou"],
                 "Dice (no BN)": without_bn["test_dice"], "IoU (no BN)": without_bn["test_iou"]})
normalization_table = pd.DataFrame(rows).set_index("Model")
print("Test Dice / IoU with and without normalization (BatchNorm), LR 0.001"); display(normalization_table)

detail_table = pd.DataFrame([{"Model": k[0], "LR": k[1], "Params": r["params"], "Best val Dice": r["best_val_dice"],
                              "Test Dice": r["test_dice"], "Test IoU": r["test_iou"], "Time (s)": r["time"]}
                             for k, r in results.items()]).set_index(["Model", "LR"])
print("All runs"); display(detail_table)

lr_table = pd.DataFrame({f"LR: {lr}": [results[(best_arch, lr)]["test_dice"], results[(best_arch, lr)]["test_iou"]]
                         for lr in (1e-2, 1e-3, 1e-4)}, index=["Test Dice", "Test IoU"])
print(f"{best_arch}: test Dice / IoU by learning rate"); display(lr_table)

# %% [markdown]
# ## Model Performance: Training and Validation Curves

# %%
fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
for col, b in enumerate((2, 3, 4)):
    for name, style in ((f"U-Net {b} blocks", "-"), (f"U-Net {b} blocks (no BN)", "--")):
        h = results[(name, LR)]["history"]
        tag = "BN" if "no BN" not in name else "no BN"
        axes[0, col].plot(h["train_loss"], style, color="tab:blue", label=f"train ({tag})")
        axes[0, col].plot(h["val_loss"], style, color="tab:orange", label=f"val ({tag})")
        axes[1, col].plot(h["train_dice"], style, color="tab:blue", label=f"train ({tag})")
        axes[1, col].plot(h["val_dice"], style, color="tab:orange", label=f"val ({tag})")
    axes[0, col].set_title(f"U-Net {b} blocks | LR {LR}"); axes[0, col].set_ylabel("BCE + Dice loss")
    axes[1, col].set_ylabel("Dice"); axes[1, col].set_xlabel("epoch"); axes[0, col].legend(fontsize=8)
plt.tight_layout(); plt.savefig("unet_curves.png", dpi=150); plt.show()

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for lr in (1e-2, 1e-3, 1e-4):
    h = results[(best_arch, lr)]["history"]
    axes[0].plot(h["val_loss"], label=f"LR {lr}"); axes[1].plot(h["val_dice"], label=f"LR {lr}")
axes[0].set_title(f"{best_arch}: validation loss"); axes[1].set_title(f"{best_arch}: validation Dice")
for ax in axes: ax.set_xlabel("epoch"); ax.legend()
plt.tight_layout(); plt.savefig("lr_curves.png", dpi=150); plt.show()

# %% [markdown]
# ## Model Demo: 4 Test Images with Label and Predictions

# %%
if Y_test is None:
    print("No test masks found: attach the Canvas zip to draw the demo with labels.")
else:
    demo_models = ["U-Net 2 blocks", "U-Net 3 blocks", "U-Net 4 blocks"]
    demo_idx = [0, 5, 10, 15]
    fig, axes = plt.subplots(len(demo_idx), 2 + len(demo_models), figsize=(3 * (2 + len(demo_models)), 3 * len(demo_idx)))
    for row, i in enumerate(demo_idx):
        panels = [(test_images[i], "Input", None), (Y_test[i, 0], "Label", "gray")]
        for m in demo_models:
            r = results[(m, LR)]
            pred = (r["test_probs"][i:i + 1] > THRESHOLD).float()
            panels.append((pred[0, 0], f"{m}\nDice {dice_iou(pred, Y_test[i:i + 1])[0]:.4f}", "gray"))
        for col, (img, title, cmap) in enumerate(panels):
            axes[row, col].imshow(img, cmap=cmap); axes[row, col].axis("off")
            axes[row, col].set_title(f"test {test_ids[i]}: {title}" if col == 0 else title, fontsize=9)
    plt.tight_layout(); plt.savefig("demo_predictions.png", dpi=150); plt.show()

# %% [markdown]
# ## Kaggle Submission and Saving the Best Weights
# The final model is the run with the best **validation** Dice (test is kept for reporting only).
# `rle_encode` is copied from the provided `make_submission.py`. The predicted masks are also saved as
# PNGs in `pred_masks/`, so `python make_submission.py pred_masks` gives the same submission.csv.

# %%
best_key = max(results, key=lambda k: results[k]["best_val_dice"])
best_result = results[best_key]
print("final model:", best_key, "| val dice", round(best_result["best_val_dice"], 4),
      "| test dice", round(best_result["test_dice"], 4), "iou", round(best_result["test_iou"], 4))
torch.save({"model_name": best_key[0], "lr": best_key[1], "state_dict": best_result["weights"],
            "channel_mean": CHANNEL_MEAN, "channel_std": CHANNEL_STD}, "best_model_weights.pt")
with open("best_model_weights.txt", "w") as f:
    f.write(f"model: {best_key[0]} | lr: {best_key[1]} | val dice: {best_result['best_val_dice']:.4f} | "
            f"test dice: {best_result['test_dice']:.4f} | test iou: {best_result['test_iou']:.4f}\n")
    for k, v in best_result["weights"].items():
        f.write(f"{k} {tuple(v.shape)}\n{v.cpu().numpy()}\n")

def rle_encode(binary):
    # same encoding as the provided make_submission.py: row-major (C order), 1-indexed "start length" pairs
    flat = binary.astype(np.uint8).reshape(-1)
    idx = np.flatnonzero(np.diff(np.r_[0, flat, 0]))
    starts, lengths = idx[::2] + 1, idx[1::2] - idx[::2]
    return " ".join(str(x) for pair in zip(starts, lengths) for x in pair)

# %% [markdown]
# ## test_model: Load the Trained Weights and Predict the Test Set

# %%
def test_model(weights_path="best_model_weights.pt", data_dir=None, out_dir="pred_masks"):
    """Loads the trained U-Net weights, predicts every test image, saves binary masks and
    submission.csv, and prints Dice/IoU if test masks are available."""
    global DATA_DIR, CSV_DIR
    if data_dir:  # e.g. a folder with the course zip's train/ and test/ folders
        DATA_DIR, CSV_DIR = data_dir, None
    checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
    model = MODEL_BUILDERS[checkpoint["model_name"]]().to(device)
    model.load_state_dict(checkpoint["state_dict"])
    ids, images, masks = load_split("test")
    x = torch.tensor(((images.astype(np.float32) / 255.0 - checkpoint["channel_mean"]) / checkpoint["channel_std"]),
                     dtype=torch.float32).permute(0, 3, 1, 2)
    preds = (predict_probs(model, x) > THRESHOLD).numpy().astype(np.uint8)[:, 0]
    os.makedirs(out_dir, exist_ok=True)
    for i, p in zip(ids, preds):
        cv2.imwrite(f"{out_dir}/{i}.png", p * 255)
    submission = pd.DataFrame({"Id": ids, "RLE": [rle_encode(p) for p in preds]})
    assert len(submission) == len(ids) == 20 and list(submission.columns) == ["Id", "RLE"]
    submission.to_csv("submission.csv", index=False)
    if masks is not None:
        dice, iou = dice_iou(torch.tensor(preds).unsqueeze(1).float(), torch.tensor((masks > 127).astype(np.float32)).unsqueeze(1))
        print(f"{checkpoint['model_name']} | test Dice {dice:.4f} | test IoU {iou:.4f}")
    return submission

submission = test_model()
print(submission.head())
