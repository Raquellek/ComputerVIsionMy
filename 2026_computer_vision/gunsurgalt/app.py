import asyncio
import cv2
import numpy as np
import torch
from fastapi import FastAPI, UploadFile, File
from model_def import InceptionModel

app = FastAPI()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_W, IMG_H = 178, 218

model = InceptionModel(num_classes=10).to(DEVICE)
state_dict = torch.load("own_res_incept5.pt", map_location=DEVICE)
model.load_state_dict(state_dict)
model.eval()

semaphore = asyncio.Semaphore(2)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def preprocess(face_img):
    face_img = cv2.resize(face_img, (IMG_W, IMG_H))
    face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    face_img = face_img.astype(np.float32) / 255.0
    face_img = np.transpose(face_img, (2, 0, 1))
    face_img = np.expand_dims(face_img, axis=0)
    return torch.tensor(face_img, dtype=torch.float32).to(DEVICE)

@app.get("/")
def home():
    return {"status": "Face landmark API running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    async with semaphore:
        image_bytes = await file.read()
        np_arr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            return {"error": "Invalid image"}

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(80, 80)
        )

        if len(faces) == 0:
            return {"face_found": False, "landmarks": []}

        x, y, w, h = sorted(faces, key=lambda r: r[2] * r[3], reverse=True)[0]
        face = frame[y:y+h, x:x+w]

        input_tensor = preprocess(face)

        with torch.no_grad():
            output = model(input_tensor)

        pred = output.squeeze().cpu().numpy().reshape(5, 2)
        pred = np.clip(pred, 0.0, 1.0)

        landmarks = []
        for nx, ny in pred:
            px = int(x + nx * w)
            py = int(y + ny * h)
            landmarks.append({"x": px, "y": py})

        return {
            "face_found": True,
            "face_box": {"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
            "landmarks": landmarks
        }