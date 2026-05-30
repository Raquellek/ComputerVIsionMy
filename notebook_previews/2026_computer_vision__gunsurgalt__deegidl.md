# 2026_computer_vision/gunsurgalt/deegidl.ipynb

Source notebook: [`2026_computer_vision/gunsurgalt/deegidl.ipynb`](../2026_computer_vision/gunsurgalt/deegidl.ipynb)

# DL Lab 3-4-5 — CelebA Face Landmarks
Локал датасет + бодит landmark CSV ашиглана.

## Cell 2

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

print('PyTorch version:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
```

## 1. Dataset

## Cell 4

```python
IMG_DIR       = "/home/detsu/Documents/vscode/DL_Lab/img_align_celeba"
LANDMARK_FILE = "/home/detsu/.cache/kagglehub/datasets/jessicali9530/celeba-dataset/versions/2/list_landmarks_align_celeba.csv"

assert os.path.isdir(IMG_DIR),        f"Зургийн хавтас олдсонгүй: {IMG_DIR}"
assert os.path.isfile(LANDMARK_FILE), f"Landmark файл олдсонгүй: {LANDMARK_FILE}"

df = pd.read_csv(LANDMARK_FILE)
print('CSV хэмжээ:', df.shape)
print(df.head())
```

## Cell 5

```python
class CelebALocal(Dataset):
    """
    img_align_celeba хавтас + list_landmarks_align_celeba.csv ашиглана.
    CSV баганууд: image_id, lefteye_x, lefteye_y, righteye_x, righteye_y,
                  nose_x, nose_y, leftmouth_x, leftmouth_y,
                  rightmouth_x, rightmouth_y
    """
    def __init__(self, img_dir, landmark_file, transform=None):
        self.img_dir   = img_dir
        self.transform = transform

        df = pd.read_csv(landmark_file)
        img_files = df.iloc[:, 0].tolist()
        landmarks = df.iloc[:, 1:].values.astype('float32')  # (N, 10)

        # Зөвхөн img_dir-д байгаа файлуудыг ашиглана
        existing = set(os.listdir(img_dir))
        mask = [f in existing for f in img_files]
        self.img_files = [f for f, m in zip(img_files, mask) if m]
        self.landmarks = landmarks[mask]

        print(f"Нийт зураг: {len(self.img_files):,}")

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img_path  = os.path.join(self.img_dir, self.img_files[idx])
        image     = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        landmarks = torch.tensor(self.landmarks[idx], dtype=torch.float32)
        return image, landmarks
```

## Cell 6

```python
transform = transforms.Compose([
    transforms.Resize((218, 178)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

full_dataset = CelebALocal(IMG_DIR, LANDMARK_FILE, transform=transform)

# Нийт датаны 2/3 → train, 1/3 → test
train_size = int(2/3 * len(full_dataset))
test_size  = len(full_dataset) - train_size
train_set, test_set = torch.utils.data.random_split(
    full_dataset, [train_size, test_size],
    generator=torch.Generator().manual_seed(42)
)

print(f"Train: {len(train_set):,}  |  Test: {len(test_set):,}")

# DataLoader — batch_size=64
train_loader = DataLoader(train_set, batch_size=64, shuffle=True,
                          num_workers=2, pin_memory=True)
test_loader  = DataLoader(test_set,  batch_size=64, shuffle=False,
                          num_workers=2, pin_memory=True)

print(f"Train batches: {len(train_loader)}  |  Test batches: {len(test_loader)}")
```

## Cell 7

```python
# Нэг batch шалгах
images, landmarks = next(iter(train_loader))
print('Image batch shape   :', images.shape)     # [64, 3, 218, 178]
print('Landmark batch shape:', landmarks.shape)  # [64, 10]
print('Landmark жишээ      :', landmarks[0])     # бодит координатууд байна уу шалгана
```

## 2. Model — ResNet18 backbone

## Cell 9

```python
from torchvision import models

class Network(nn.Module):
    """ResNet18 backbone — landmark regression (10 output)"""
    def __init__(self, num_classes=10):
        super().__init__()
        self.model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.model.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2,
                                     padding=3, bias=False)
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)

    def forward(self, x):
        # Regression тул ReLU хэрэггүй — координат сөрөг байж болно
        return self.model(x)


# Хурдан шалгалт
dummy = torch.rand(2, 3, 218, 178)
net   = Network(10)
out   = net(dummy)
print('Network output shape:', out.shape)  # [2, 10]
```

## 3. Training — 3 epoch, batch 64

## Cell 11

```python
from torch.optim.lr_scheduler import StepLR


def train(model, device, train_loader, optimizer, epoch):
    model.train()
    total_loss = 0
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss   = F.mse_loss(output, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        if batch_idx % 100 == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.4f}'.format(
                epoch,
                batch_idx * len(data),
                len(train_loader.dataset),
                100. * batch_idx / len(train_loader),
                loss.item()))
    avg = total_loss / len(train_loader)
    print(f'  => Epoch {epoch} avg train loss: {avg:.4f}')


def test(model, device, test_loader):
    model.eval()
    test_loss = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output     = model(data)
            test_loss += F.mse_loss(output, target, reduction='sum').item()
    test_loss /= len(test_loader.dataset)
    print(f'Test set: Average loss: {test_loss:.4f}\n')
    return test_loss


def main():
    epochs = 3
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using device:', device)

    model     = Network(10)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = StepLR(optimizer, step_size=1, gamma=0.5)

    best_loss = float('inf')
    for epoch in range(1, epochs + 1):
        train(model, device, train_loader, optimizer, epoch)
        val_loss = test(model, device, test_loader)
        scheduler.step()

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), './best_model.pt')
            print(f'  => Best model saved (loss={best_loss:.4f})')

    torch.save(model.state_dict(), './final_model.pt')
    print('Training complete.')
    return model


model = main()
```

## 4. Inference — нүүрний цэгүүдийг зурагт харуулах

## Cell 13

```python
def show_landmarks(image_tensor, pred_landmarks, true_landmarks=None):
    img_np = image_tensor.permute(1, 2, 0).cpu().numpy()
    mean   = np.array([0.485, 0.456, 0.406])
    std    = np.array([0.229, 0.224, 0.225])
    img_np = np.clip(img_np * std + mean, 0, 1)

    plt.figure(figsize=(5, 6))
    plt.imshow(img_np)

    pred = pred_landmarks.reshape(-1, 2)
    plt.scatter(pred[:, 0], pred[:, 1],
                c='red', s=80, marker='x', linewidths=2, label='Predicted')

    if true_landmarks is not None:
        true = true_landmarks.reshape(-1, 2)
        plt.scatter(true[:, 0], true[:, 1],
                    c='lime', s=80, marker='o', linewidths=2,
                    facecolors='none', label='Ground truth')

    labels = ['left_eye', 'right_eye', 'nose', 'left_mouth', 'right_mouth']
    for i, label in enumerate(labels):
        plt.annotate(label, pred[i], color='red', fontsize=7,
                     xytext=(5, 5), textcoords='offset points')

    plt.legend(loc='upper right')
    plt.axis('off')
    plt.title('Face Landmark Detection')
    plt.tight_layout()
    plt.show()


def inference(model, dataset, device, idx=0):
    model.eval()
    with torch.no_grad():
        image, true_lm = dataset[idx]
        inp    = image.unsqueeze(0).to(device)
        output = model(inp).cpu().squeeze()  # (10,)
        loss   = F.mse_loss(output, true_lm).item()
        print(f'MSE loss     : {loss:.4f}')
        print(f'Predicted    : {output.numpy().round(1)}')
        print(f'Ground truth : {true_lm.numpy().round(1)}')
        show_landmarks(image, output.numpy(), true_lm.numpy())


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Test set-ийн эхний 3 зургийг харуулах
for i in range(3):
    print(f'\n--- Зураг {i} ---')
    inference(model, test_set, device, idx=i)
```

## Cell 14

```python
import cv2
import numpy as np
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = Network(10)
model = model.to(device)

state_dict = torch.load("final_model.pt", map_location=device)
model.load_state_dict(state_dict)
model.eval()

print("Model loaded successfully")

cap = cv2.VideoCapture(0)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

IMG_W, IMG_H = 178, 218   # training size


def build_face_quad(x, y, w, h, frame_shape, mx_ratio=0.20, my_ratio=0.25):
    """
    Haar detector-ийн face bbox дээр margin нэмээд 4 булангийн цэг гаргана.
    Return:
        src_pts: (4,2) float32  -> original frame дээрх нүүрний quad
    """
    H, W = frame_shape[:2]

    mx = int(w * mx_ratio)
    my = int(h * my_ratio)

    x1 = max(0, x - mx)
    y1 = max(0, y - my)
    x2 = min(W - 1, x + w + mx)
    y2 = min(H - 1, y + h + my)

    # top-left, top-right, bottom-right, bottom-left
    src_pts = np.array([
        [x1, y1],
        [x2, y1],
        [x2, y2],
        [x1, y2]
    ], dtype=np.float32)

    return src_pts


def get_perspective_matrices(src_pts, dst_w=IMG_W, dst_h=IMG_H):
    """
    src_pts: original frame дээрх 4 цэг
    dst_pts: canonical нүүрний координат (model input size)
    Return:
        M     : original -> warped
        M_inv : warped   -> original
    """
    dst_pts = np.array([
        [0, 0],
        [dst_w - 1, 0],
        [dst_w - 1, dst_h - 1],
        [0, dst_h - 1]
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    M_inv = cv2.getPerspectiveTransform(dst_pts, src_pts)

    return M, M_inv


def warp_face_with_perspective(frame, src_pts, out_w=IMG_W, out_h=IMG_H):
    """
    Original frame дээрх face quad-г canonical хэмжээ рүү perspective warp хийнэ.
    """
    M, M_inv = get_perspective_matrices(src_pts, out_w, out_h)
    warped = cv2.warpPerspective(frame, M, (out_w, out_h))
    return warped, M, M_inv


def preprocess_warped(face_img):
    """
    Warped face-г model input tensor болгоно.
    """
    face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    face_img = face_img.astype(np.float32) / 255.0
    face_img = np.transpose(face_img, (2, 0, 1))   # HWC -> CHW
    face_img = np.expand_dims(face_img, axis=0)    # add batch
    return torch.tensor(face_img, dtype=torch.float32).to(device)


def predict_landmarks_with_perspective(frame, face_rect):
    """
    face_rect: (x, y, w, h) from Haar detector

    Return:
        points_original : original frame дээр буцсан landmark цэгүүд [(x,y), ...]
        src_pts         : нүүрний expanded quad
        warped_face     : model руу орсон transformed face
    """
    x, y, w, h = face_rect

    # 1) face box -> expanded quad
    src_pts = build_face_quad(x, y, w, h, frame.shape)

    # 2) perspective warp to canonical face
    warped_face, M, M_inv = warp_face_with_perspective(frame, src_pts, IMG_W, IMG_H)

    if warped_face.size == 0:
        return None, None, None

    # 3) preprocess and inference
    input_tensor = preprocess_warped(warped_face)

    with torch.no_grad():
        output = model(input_tensor)

    pred = output.squeeze().cpu().numpy().reshape(5, 2)

    # Хэрвээ model raw logit өгч байвал uncomment хийж туршиж болно
    # pred = 1 / (1 + np.exp(-pred))

    pred = np.clip(pred, 0.0, 1.0)

    # 4) normalized landmark -> warped image pixel coords
    warped_points = []
    for nx, ny in pred:
        px = nx * (IMG_W - 1)
        py = ny * (IMG_H - 1)
        warped_points.append([px, py])

    warped_points = np.array(warped_points, dtype=np.float32).reshape(-1, 1, 2)

    # 5) warped coords -> original frame coords
    original_points = cv2.perspectiveTransform(warped_points, M_inv)
    original_points = original_points.reshape(-1, 2)

    points_original = [(int(px), int(py)) for px, py in original_points]

    return points_original, src_pts, warped_face


while True:
    ret, frame = cap.read()
    if not ret:
        break

    display = frame.copy()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80)
    )

    if len(faces) > 0:
        # хамгийн том нүүр
        x, y, w, h = sorted(faces, key=lambda r: r[2] * r[3], reverse=True)[0]

        points_original, src_pts, warped_face = predict_landmarks_with_perspective(
            frame, (x, y, w, h)
        )

        if points_original is not None:
            # Landmark зурах
            for i, (px, py) in enumerate(points_original):
                cv2.circle(display, (px, py), 4, (0, 255, 0), -1)
                cv2.putText(
                    display, str(i), (px + 3, py - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1
                )

            # Haar detected face box
            cv2.rectangle(display, (x, y), (x + w, y + h), (255, 0, 0), 2)

            # Perspective quad
            quad = src_pts.astype(np.int32)
            cv2.polylines(display, [quad], isClosed=True, color=(0, 255, 255), thickness=2)

            # хүсвэл warped нүүрийг тусад нь харуулж болно
            cv2.imshow("Warped Face", warped_face)

    else:
        cv2.putText(
            display, "Face not found", (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2
        )

    cv2.imshow("Webcam Test", display)

    if cv2.waitKey(1) & 0xFF == 27:   # ESC
        break

cap.release()
cv2.destroyAllWindows()
```

