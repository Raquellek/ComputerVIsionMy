# 2026_computer_vision/mongolian_animal_classification_transfer_learning.ipynb

Source notebook: [`2026_computer_vision/mongolian_animal_classification_transfer_learning.ipynb`](../2026_computer_vision/mongolian_animal_classification_transfer_learning.ipynb)

# Animal Classification with Transfer Learning

## 1. Шаардлагатай сан суулгах

## Cell 3

```python
# import shutil
# shutil.rmtree("/content/scraped_images", ignore_errors=True)
# shutil.rmtree("/content/clean_images",   ignore_errors=True)
# shutil.rmtree("/content/dataset",        ignore_errors=True)
# shutil.rmtree("/content/checkpoints",    ignore_errors=True)
# shutil.rmtree("/content/lightning_logs",           ignore_errors=True)
```

## Cell 4

```python
!pip install -q icrawler
```

## 2. Scrape images from Google
Google-ээс зураг татаж (автоматаар цуглуулж) авах

“Ангилал (class) бүрийн хувьд ойролцоогоор 120 зураг татагдаж, тус тусын хавтасанд хадгалагдана.

## Cell 7

```python
import warnings, logging
# 🔇 Silence warnings + logs
warnings.filterwarnings("ignore")
logging.getLogger().setLevel(logging.ERROR)
warnings.simplefilter("ignore", DeprecationWarning)
```

## Cell 8

```python
from icrawler.builtin import BingImageCrawler # Bing-ээс зураг татах зориулалттай сан.
import os

keywords = {
    "camel": [
        "Bactrian camel Mongolia",
        "Mongolian camel desert",
        "camel in Gobi Mongolia",
        "Mongolian two-humped camel"
    ],
    "horse": [
        "Mongolian horse grassland",
        "Mongolian horse steppe",
        "horse in Mongolia",
        "Mongolian wild horse"
    ],
    "yak": [
        "yak Mongolia",
        "Mongolian yak",
        "yak in Mongolian mountains",
        "black yak Mongolia"
    ],
    "sheep": [
        "Mongolian sheep",
        "sheep in Mongolia",
        "Mongolian fat-tailed sheep",
        "flock of sheep Mongolia"
    ],
    "goat": [
        "Mongolian goat",
        "goat in Mongolia",
        "cashmere goat Mongolia",
        "herd of goats Mongolia"
    ]
}


IMAGES_PER_KEYWORD = 100
BASE_DIR = "/content/scraped_images"

for animal, search_terms in keywords.items():
    animal_dir = os.path.join(BASE_DIR, animal)
    os.makedirs(animal_dir, exist_ok=True)

    for term in search_terms:
        print(f"Scraping: '{term}' → {animal_dir}")
        crawler = BingImageCrawler(storage={"root_dir": animal_dir})
        crawler.crawl(keyword=term, max_num=IMAGES_PER_KEYWORD)

print("\n✅ Done! All images downloaded.")
```

## 3. Цуглуулсан (татсан) зургуудыг урьдчилан боловсруулах → Ашиглахад бэлэн өгөгдлийн сан бэлдэх

## Cell 10

```python
!pip install -q pytorch-lightning torchvision Pillow
```

## Cell 11

```python
# ============================================================
#  Preprocess Scraped Images → Ready-to-Use Dataset
# ============================================================

import os
import shutil
import random
from PIL import Image, UnidentifiedImageError

# ── STEP 1: CONFIG ───────────────────────────────────────────
RAW_DIR    = "/content/scraped_images"  # scraped images
OUTPUT_DIR = "/content/dataset"         # final dataset

TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
SEED        = 42
random.seed(SEED)

# ── STEP 2: REMOVE CORRUPT IMAGES ────────────────────────────
# Some downloaded images may be broken — we skip those
CLEAN_DIR = "/content/clean_images"

for animal in os.listdir(RAW_DIR):
    src  = os.path.join(RAW_DIR,   animal)
    dest = os.path.join(CLEAN_DIR, animal)
    os.makedirs(dest, exist_ok=True)

    kept, removed = 0, 0
    for fname in os.listdir(src):
        fpath = os.path.join(src, fname)
        try:
            with Image.open(fpath) as img:
                img.verify()            # catch corrupt files
            with Image.open(fpath) as img:
                img.convert("RGB")      # ensure all images are RGB
            shutil.copy(fpath, os.path.join(dest, fname))
            kept += 1
        except Exception:
            removed += 1               # silently skip bad images

    print(f"{animal}: ✅ {kept} kept  ❌ {removed} removed")

# ── STEP 3: SPLIT INTO TRAIN / VAL / TEST ────────────────────
# Organise into folders that PyTorch can read directly
#
# dataset/
#   train/camel/  train/horse/  train/yak/
#   val/camel/    val/horse/    val/yak/
#   test/camel/   test/horse/   test/yak/

for animal in os.listdir(CLEAN_DIR):
    images = os.listdir(os.path.join(CLEAN_DIR, animal))
    random.shuffle(images)

    n       = len(images)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)

    splits = {
        "train" : images[:n_train],
        "val"   : images[n_train : n_train + n_val],
        "test"  : images[n_train + n_val:]
    }

    for split, files in splits.items():
        dest = os.path.join(OUTPUT_DIR, split, animal)
        os.makedirs(dest, exist_ok=True)
        for f in files:
            shutil.copy(os.path.join(CLEAN_DIR, animal, f),
                        os.path.join(dest, f))

    print(f"{animal}: {len(splits['train'])} train | "
          f"{len(splits['val'])} val | {len(splits['test'])} test")

print("\n✅ Dataset ready at", OUTPUT_DIR)
```

## 4. ResNet18 загварыг fine-tuning хийх — Mongolian Animals (camel / horse / yak)

## Cell 13

```python
# ── INSTALL & IMPORTS ────────────────────────────────────────
# !pip install pytorch-lightning torchvision --quiet

# ==============================================================
# Fine-tuning ResNet18 — Mongolian Animals (camel / horse / yak)
# ==============================================================

import os
import torch
import torch.nn as nn
import pytorch_lightning as pl
import matplotlib.pyplot as plt
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split
from torchmetrics.classification import MulticlassAccuracy

# ── STEP 1: CONFIG ───────────────────────────────────────────
DATA_DIR    = "/content/dataset"
BATCH_SIZE  = 32
NUM_EPOCHS  = 30
LR          = 1e-4
NUM_CLASSES = 5   # camel, horse, yak

# ── STEP 2: TRANSFORMS ───────────────────────────────────────
# ResNet18 needs 224×224 images
transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# ── STEP 3: DATA ─────────────────────────────────────────────
train_ds = datasets.ImageFolder(os.path.join(DATA_DIR, "train"), transforms)
val_ds   = datasets.ImageFolder(os.path.join(DATA_DIR, "val"),   transforms)
test_ds  = datasets.ImageFolder(os.path.join(DATA_DIR, "test"),  transforms)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE)

print(f"Classes: {train_ds.classes}")
print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")
```

## Cell 14

```python
class_names = train_ds.classes
num_classes = len(class_names)
```

## Cell 15

```python
import matplotlib.pyplot as plt
import numpy as np

# Create a dictionary to store one image per class
class_images = {}

# Iterate through the training dataset to find one image for each class
for img, label in train_ds:
    if class_names[label] not in class_images:
        class_images[class_names[label]] = img
    if len(class_images) == num_classes:
        break

# Plot one image for each class
plt.figure(figsize=(10, 5))
for i, (class_name, img) in enumerate(class_images.items()):
    plt.subplot(1, num_classes, i + 1)
    plt.imshow(np.transpose(img.numpy(), (1, 2, 0)))
    plt.title(class_name)
    plt.axis("off")
plt.tight_layout()
plt.show()
```

## Cell 16

```python
class AnimalClassifier(pl.LightningModule):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.model = models.resnet18(weights="IMAGENET1K_V1")
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)
        self.loss_fn = nn.CrossEntropyLoss()
        self.acc = MulticlassAccuracy(num_classes=num_classes)
        self.train_losses = []
        self.val_losses = []

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)
        self.log("train_loss", loss, prog_bar=True)
        self.train_losses.append(loss.detach().cpu())
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)
        acc = self.acc(logits, y)
        self.log("val_loss", loss, prog_bar=True)
        self.log("val_acc", acc, prog_bar=True)
        self.val_losses.append(loss.detach().cpu())

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=1e-4)
```

## Cell 17

```python
# ── STEP 5: CALLBACKS ────────────────────────────────────────
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping

checkpoint = ModelCheckpoint(monitor="val_loss", mode="min", save_top_k=1)
early_stop = EarlyStopping(monitor="val_loss",  mode="min", patience=10)


# ── STEP 6: TRAIN ────────────────────────────────────────────
model   = AnimalClassifier()
trainer = pl.Trainer(
    max_epochs=NUM_EPOCHS,
    accelerator="auto",
    callbacks=[checkpoint, early_stop]
)

trainer.fit(model, train_loader, val_loader)
```

## Cell 18

```python
plt.plot(model.train_losses, label="Train Loss")
plt.plot(model.val_losses, label="Val Loss")
plt.legend()
plt.title("Training Progress")
plt.xlabel("Step")
plt.ylabel("Loss")
plt.show()
```

## 5. Make predictions

## Cell 20

```python
best_model = AnimalClassifier.load_from_checkpoint(checkpoint.best_model_path)
best_model.eval()
best_model.cuda() # Move the model to the GPU

img, label = val_ds[0]
with torch.no_grad():
    pred = best_model(img.unsqueeze(0).cuda()).argmax().item()

print("True label:", class_names[label])
print("Predicted :", class_names[pred])
```

## Cell 21

```python
import matplotlib.pyplot as plt
import numpy as np

# Make predictions for the 5 random images in the test dataset
num_images_to_predict = 5
image_idxs_to_predict = np.random.choice(len(test_ds), num_images_to_predict, replace=False)

plt.figure(figsize=(15, 5))
j = 0
for i in image_idxs_to_predict:
    j += 1
    img, true_label = test_ds[i]

    with torch.no_grad():
        # Move image to GPU and unsqueeze for batch dimension
        input_img = img.unsqueeze(0).cuda()
        predicted_logits = best_model(input_img)
        predicted_label = predicted_logits.argmax().item()

    # Convert image tensor to numpy for plotting
    img_np = np.transpose(img.numpy(), (1, 2, 0))

    plt.subplot(1, num_images_to_predict, j)
    plt.imshow(img_np)
    plt.title(f"True: {class_names[true_label]}\nPred: {class_names[predicted_label]}",
              color='green' if true_label == predicted_label else 'red')
    plt.axis("off")

plt.tight_layout()
plt.show()
```

