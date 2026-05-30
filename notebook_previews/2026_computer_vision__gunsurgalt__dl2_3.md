# 2026_computer_vision/gunsurgalt/dl2_3.ipynb

Source notebook: [`2026_computer_vision/gunsurgalt/dl2_3.ipynb`](../2026_computer_vision/gunsurgalt/dl2_3.ipynb)

## Cell 1

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import numpy as np
import matplotlib.pyplot as plt
```

## Cell 2

```python
from torch.utils.data import Dataset, DataLoader
from skimage import io, transform
import os

transform = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
])

class FaceLandmarksDataset(Dataset):
    """Face Landmarks dataset."""

    def __init__(self, csv_file, img_root_dir, transform=None):
        self.landmarks_frame = []
        file = open(csv_file, "r")
        while True:
            content=file.readline()
            if not content:
                break
            self.landmarks_frame.append(content.split(","))
        file.close()
        self.landmarks_frame = self.landmarks_frame[2:]

        self.img_root_dir = img_root_dir
        self.transform = transform

    def __len__(self):
        return len(self.landmarks_frame)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        img_name = os.path.join(self.img_root_dir, self.landmarks_frame[idx][0])
        image = io.imread(img_name)
        landmarks = self.landmarks_frame[idx][1:]
        landmarks = np.array([landmarks], dtype=float).reshape(-1, 2)
        scaled_landmarks = landmarks.copy()
        scaled_landmarks[:, 0], scaled_landmarks[:, 1] = scaled_landmarks[:, 0] / 178, scaled_landmarks[:, 1] / 218
        if self.transform:
            image_tr = self.transform(image)
        scaled_landmarks = scaled_landmarks.reshape(-1)
        sample = {'image': image, 'image_tr':image_tr, 'landmarks': landmarks, 'scaled_landmarks': scaled_landmarks}

        return sample
```

## Cell 3

```python
full_dataset = FaceLandmarksDataset("/workspace/celeba/list_landmarks_align_celeba.csv", "/workspace/celeba/img_align_celeba", transform=transform)
train_size = int(0.8 * len(full_dataset))
test_size = len(full_dataset) - train_size
train_set, test_set = torch.utils.data.random_split(full_dataset, [train_size, test_size])

print(train_set.__len__(), test_set.__len__())
```

## Cell 4

```python
sample  = full_dataset[0]
print(sample.keys())
print(sample["image_tr"].shape)
```

## Cell 5

```python
sample = train_set[1000]
landmarks = sample['landmarks']
image = sample['image']
print(sample['image_tr'][0,:5,0:5])
print(sample['scaled_landmarks'].shape)
# def show_landmarks(image, landmarks):
#     """Show image with landmarks"""
#     plt.imshow(image)
#     plt.scatter(landmarks[:, 0], landmarks[:, 1], s=5, marker='.', c='r')
#     plt.pause(0.001)  # pause a bit so that plots are updated

print(train_set[0])
```

## Cell 6

```python
dataloader = DataLoader(train_set, batch_size=4,
                        shuffle=True, num_workers=0)
```

## Cell 7

```python
print(image.shape)
print(landmarks.shape)
```

## Cell 8

```python
for i in dataloader:
    print(i['image'].shape)
    landmarks = i['landmarks']
    image = i['image']
    print(image, landmarks)
    break
    # print(i['scaled_landmarks'].shape, i['scaled_landmarks'])
    # plt.figure()
    # show_landmarks(image,
    #             landmarks)
    # plt.show()
    # break
```

## Cell 9

```python
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_chanels, **kwargs):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_chanels, **kwargs)
        self.bn = nn.BatchNorm2d(out_chanels)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))

class InceptionBlock(nn.Module):
    def __init__(self,  in_channels,  out_1x1, red_3x3, out_3x3, red_5x5, out_5x5, out_pool):

        super(InceptionBlock, self).__init__()
        self.branch1 = ConvBlock(in_channels, out_1x1, kernel_size=1)
        self.branch2 = nn.Sequential(
            ConvBlock(in_channels, red_3x3, kernel_size=1, padding=0),
            ConvBlock(red_3x3, out_3x3, kernel_size=3, padding=1))
        self.branch3 = nn.Sequential(
            ConvBlock(in_channels, red_5x5, kernel_size=1),
            ConvBlock(red_5x5, out_5x5, kernel_size=5, padding=2))
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, padding=1, stride=1),
            ConvBlock(in_channels, out_pool, kernel_size=1))

    def forward(self, x):
        branches = (self.branch1, self.branch2, self.branch3, self.branch4)
        return torch.cat([branch(x) for branch in branches], 1)
```

## Cell 10

```python
class InceptionModel(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        self.conv1 = ConvBlock(3, 64, kernel_size=7, stride=2, padding=3)
        self.conv2 = ConvBlock(64, 192, kernel_size=3, padding=1)
        self.conv3 = ConvBlock(192, 128, kernel_size=1)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.inception1 = InceptionBlock(128, 64, 96, 128, 16, 32, 32)   # 256
        self.inception2 = InceptionBlock(256, 128, 128, 192, 32, 96, 64) # 480
        self.inception3 = InceptionBlock(480, 192, 96, 208, 16, 48, 64)  # 512

        self.avgpool = nn.AdaptiveAvgPool2d((4, 4))
        self.dropout = nn.Dropout(0.1)
        self.fc = nn.Linear(512 * 4 * 4, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.pool(x)

        x = self.inception1(x)
        x = self.inception2(x)
        x = self.inception3(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        return x
```

## Cell 11

```python
dummy_input = torch.rand(8,3,218,178)
print(dummy_input.shape)
```

## Cell 12

```python
net = InceptionModel(num_classes=10)
out = net(dummy_input)

print(out.shape)
```

## Cell 13

```python
net
```

## Cell 14

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import StepLR
import numpy as np

criterion = nn.SmoothL1Loss()


def inference(model, device):
    model.eval()
    with torch.no_grad():
        data = test_set[-1]

        image = torch.tensor(data["image_tr"], dtype=torch.float32).unsqueeze(0).to(device)
        target = torch.tensor(data["scaled_landmarks"], dtype=torch.float32).unsqueeze(0).to(device)

        print("image shape:", image.shape)

        output = model(image)   # [1, 10]

        pred = output.squeeze(0).cpu().numpy().reshape(-1, 2)
        true = target.squeeze(0).cpu().numpy().reshape(-1, 2)

        # scaled_landmarks нь 0~1 гэж үзэв
        pred[:, 0] *= 178
        pred[:, 1] *= 218

        true[:, 0] *= 178
        true[:, 1] *= 218

        pred = pred.astype(np.int32)
        true = true.astype(np.int32)

        loss = criterion(output, target).item()

        print("loss:", loss)
        print("pred landmarks:\n", pred)
        print("true landmarks:\n", true)


def train(model, device, train_loader, optimizer, epoch):
    model.train()
    running_loss = 0.0

    for batch_idx, data in enumerate(train_loader):
        image = data["image_tr"].to(device).float()
        target = data["scaled_landmarks"].to(device).float()

        optimizer.zero_grad()
        output = model(image)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        if batch_idx % 100 == 0:
            print(
                'Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                    epoch,
                    batch_idx * len(image),
                    len(train_loader.dataset),
                    100. * batch_idx / len(train_loader),
                    loss.item()
                )
            )

    print("Train avg loss:", running_loss / len(train_loader))


def test(model, device, test_loader):
    model.eval()
    test_loss = 0.0

    with torch.no_grad():
        for data in test_loader:
            image = data["image_tr"].to(device).float()
            target = data["scaled_landmarks"].to(device).float()

            output = model(image)
            loss = criterion(output, target)
            test_loss += loss.item()

    test_loss /= len(test_loader)
    print('\nTest set: Average loss: {:.6f}\n'.format(test_loss))


def save_checkpoint(state, filename='checkpoint.pth'):
    torch.save(state, filename)
    print(f"Checkpoint saved: {filename}")


def load_checkpoint(model, optimizer, scheduler, filename='checkpoint.pth'):
    if not os.path.exists(filename):
        print(f"No checkpoint found at {filename}. Starting from scratch.")
        return 1

    checkpoint = torch.load(filename, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    print(f"Checkpoint loaded: {filename} (resume from epoch {start_epoch})")
    return start_epoch


def main():
    epochs = 2
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using device:', device)

    train_loader = DataLoader(train_set, batch_size=64, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=64, shuffle=False, num_workers=0)

    model = InceptionModel(num_classes=10).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    scheduler = StepLR(optimizer, step_size=5, gamma=0.7)

    checkpoint_path = './checkpoint.pth'
    start_epoch = load_checkpoint(model, optimizer, scheduler, checkpoint_path)

    try:
        for epoch in range(start_epoch, epochs + 1):
            train(model, device, train_loader, optimizer, epoch)
            test(model, device, test_loader)
            scheduler.step()

            save_checkpoint({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
            }, checkpoint_path)

    except KeyboardInterrupt:
        print('\nTraining interrupted by user. Saving current checkpoint...')
        save_checkpoint({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
        }, checkpoint_path)

    finally:
        torch.save(model.state_dict(), './own_res_incept5.pt')
        print('Final model state saved to own_res_incept5.pt')
        inference(model, device)
```

## Cell 15

```python
main()
```

## Cell 16

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = InceptionModel(num_classes=10)      # train хийсэн model
model = model.to(device)

state_dict = torch.load("own_res_incept5.pt", map_location=device)
model.load_state_dict(state_dict)

model.eval()

print("Model loaded successfully")
```

## Cell 17

```python
import cv2
import numpy as np
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = InceptionModel(num_classes=10)
model = model.to(device)

state_dict = torch.load("own_res_incept5.pt", map_location=device)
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

