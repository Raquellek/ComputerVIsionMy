# 2025_Vision/lab8.ipynb

Source notebook: [`2025_Vision/lab8.ipynb`](../2025_Vision/lab8.ipynb)

## Cell 1

```python
%matplotlib inline
import cv2
from matplotlib import pyplot as plt
import numpy as np
from PIL import Image
```

## Cell 2

```python
image = Image.open('/home/margd/Vision/Dropped Image.png')
plt.imshow(image)
plt.show()
```

## Cell 3

```python
# улаан цэг тэмплэт олох x1,y1, x2,y2
# тойрогын цэгийг томруулах морфлогийн арга ашиглах
# байнуудын тойргийн радиусуудыг олох
# улаан цэгийн bounding box олоод тойргын төв цэгийг тодорхойлох
# улаан цэгийн төв аль тойрогт багтаж байгааг тодорхойлох r1<sqrt(x^2+y^2)<r2
# авсан оноог тоолж нийлбэрийг хэвлэх 64 оноо
```

## Cell 4

```python
template = np.array(image)[262:271,497:506]
plt.imshow(template)
plt.show()
```

## Cell 5

```python
result = cv2.matchTemplate(np.array(image)[:,:], template[:,:], cv2.TM_CCOEFF_NORMED)
plt.imshow(result)
plt.show()
```

## Cell 6

```python
plt.hist(result)
plt.show()
```

## Cell 7

```python
# result[result>4.3e7]=255
# result[result<4.3e7]=0
```

## Cell 8

```python
# result
```

## Cell 9

```python
plt.imshow(result)
plt.show()
```

## Cell 10

```python
min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
```

## Cell 11

```python
print( min_val, max_val, min_loc, max_loc)
```

## Cell 12

```python
w, h, c = template.shape[::-1]
top_left = max_loc
bottom_right = (top_left[0] + w, top_left[1] + h)
image = np.array(image)
cv2.rectangle(np.array(image),top_left, bottom_right, 255, 2)
plt.imshow(image)
plt.show()
```

## Cell 13

```python
import cv2 as cv
import numpy as np
from matplotlib import pyplot as plt
img_rgb = cv.imread('/home/margd/Vision/Dropped Image.png')
assert img_rgb is not None, "file could not be read, check with os.path.exists()"
img_gray = cv.cvtColor(img_rgb, cv.COLOR_BGR2GRAY)
template = np.array(img_gray)[262:271,497:506]
assert template is not None, "file could not be read, check with os.path.exists()"
w, h = template.shape[::-1]
res = cv.matchTemplate(img_gray,template,cv.TM_CCOEFF_NORMED)
threshold = 0.8
loc = np.where( res >= threshold)
for pt in zip(*loc[::-1]):
    cv.rectangle(img_rgb, pt, (pt[0] + w, pt[1] + h), (0,255,0), 2)
```

## Cell 14

```python
%matplotlib inline
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

image_path = '/home/margd/Vision/Dropped Image.png' 
assert os.path.exists(image_path), f"File not found: {image_path}"

bgr = cv2.imread(image_path)
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

plt.figure(figsize=(8,8))
plt.imshow(rgb)
plt.title('Original Image')
plt.axis('off')
plt.show()
```

## Cell 15

```python
# --- Улаан цэгийн өнгийн хүрээг HSV орон зайд тодорхойлох ---
# (Хэрвээ цэг нь цэнхэр бол: lower_blue=np.array([100,100,100]), upper_blue=np.array([130,255,255]))
lower_red1 = np.array([0, 100, 100])
upper_red1 = np.array([10, 255, 255])
lower_red2 = np.array([170, 100, 100])
upper_red2 = np.array([180, 255, 255])

# Маск үүсгэх (улаан өнгийн бүх хүрээг хамруулах)
mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
mask = mask1 + mask2  # Хоёрыг нийлүүлнэ

# --- Contour-оор боломжит цэгүүдийг олох ---
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# --- Жижиг дуу чимээг арилгаж, цэгүүдийн төвийг тодорхойлох ---
points = []
min_area = 5  # Цэгийн хамгийн бага талбай (цагаан жижиг толбо шиг дуу чимээг хаях)

for cnt in contours:
    area = cv2.contourArea(cnt)  # Contour-ийн талбайг тооцох
    if area > min_area:          # Хэт жижиг талбайг үл тоомсорлох
        M = cv2.moments(cnt)     # Центроидийг тооцох moments ашиглан
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])  # X координат
            cy = int(M["m01"] / M["m00"])  # Y координат
            points.append((cx, cy))        # Цэгийн координатыг жагсаалтанд нэмэх
            # Зураг дээр тэмдэглэх
            cv2.circle(rgb, (cx, cy), 3, (0, 255, 0), -1)

# --- Олдсон улаан цэгүүдийн координатыг хэвлэх ---
print("Олдсон улаан цэгийн координатууд (x, y пикселээр):")
for i, point in enumerate(points, 1):
    print(f"Цэг {i}: {point}")
```

## Cell 16

```python
# Улаан өнгөний хязгаар тогтоох
red_mask = cv2.bitwise_or(mask1, mask2)

kernel = np.ones((5,5), np.uint8)
red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)
red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)

plt.figure(figsize=(8,8))
plt.imshow(red_mask, cmap='gray')
plt.title('Red Dots Mask')
plt.axis('off')
plt.show()
```

## Cell 17

```python
# Contour олох
contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

red_dots = []
image_with_boxes = rgb.copy()
min_area = 5

for cnt in contours:
    area = cv2.contourArea(cnt)
    if area > min_area:
        x, y, w, h = cv2.boundingRect(cnt)
        cx = x + w // 2
        cy = y + h // 2
        red_dots.append({'center': (cx, cy), 'bbox': (x, y, w, h), 'area': area})
        cv2.rectangle(image_with_boxes, (x,y), (x+w, y+h), (255,0,0), 2)
        cv2.circle(image_with_boxes, (cx,cy), 3, (0,255,0), -1)

plt.figure(figsize=(8,8))
plt.imshow(image_with_boxes)
plt.title(f'Red Dots Detected ({len(red_dots)} points)')
plt.axis('off')
plt.show()

print(f"Олдсон улаан цэгийн тоо: {len(red_dots)}")
```

## Cell 18

```python
# Байны төвийг илрүүлэх функц
def detect_crosshair_center(gray):
    # Ирмэг илрүүлэх
    g = cv2.GaussianBlur(gray, (3, 3), 0.5)
    edges = cv2.Canny(g, 50, 150, apertureSize=3, L2gradient=True)
    H, W = gray.shape[:2]

    # HoughLinesP ашиглан шулуунууд илрүүлэх
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=120,
                            minLineLength=int(0.4*min(H, W)), maxLineGap=10)
    if lines is None:
        return None

    vertical, horizontal = [], []
    for x1, y1, x2, y2 in lines[:, 0]:
        dx, dy = x2 - x1, y2 - y1
        if abs(dx) < abs(dy) * 0.2:
            vertical.append((x1, y1, x2, y2))
        elif abs(dy) < abs(dx) * 0.2:
            horizontal.append((x1, y1, x2, y2))

    if not vertical or not horizontal:
        return None

    def avg_line(L):
        L = sorted(L, key=lambda t: (t[2]-t[0])**2 + (t[3]-t[1])**2, reverse=True)[:5]
        return np.mean(np.array(L), axis=0)

    vx1, vy1, vx2, vy2 = avg_line(vertical)
    hx1, hy1, hx2, hy2 = avg_line(horizontal)

    # Төвийн координат
    x_v = (vx1 + vx2) / 2
    y_h = (hy1 + hy2) / 2

    cx, cy = int(round(x_v)), int(round(y_h))
    return (cx, cy)
```

## Cell 19

```python
center = detect_crosshair_center(gray)
if center is None:
    print("Crosshair not found — fallback to image center.")
    center = (gray.shape[1] // 2, gray.shape[0] // 2)

cx, cy = center

# Төвийг зураг дээр тэмдэглэх
ann = rgb.copy()
cv2.drawMarker(ann, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 24, 2)
plt.figure(figsize=(8,8))
plt.imshow(ann)
plt.title("Detected Crosshair Center")
plt.axis("off")
plt.show()
```

## Cell 20

```python
print(f"Crosshair center: {cx}, {cy}")
```

## Cell 21

```python
# --- Тойрог илрүүлэх ---
blur = cv2.medianBlur(gray, 5)
circles = cv2.HoughCircles(
    blur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=20,
    param1=100, param2=50, minRadius=10, maxRadius=int(0.6 * min(gray.shape))
)

if circles is not None:
    C = np.uint16(np.around(circles[0]))
    C = sorted(C, key=lambda c: c[2])  # радиусаар эрэмбэлэх
    x0, y0, r0 = C[0]
    print(f"✅ Илэрсэн хамгийн жижиг тойргийн радиус: {r0}px")
```

## Cell 22

```python


# --- Байны төвийг зурагны дунд гэж авна ---
H, W = gray.shape[:2]
center = (cx, cy)
print(f"Center = {center}")

# --- Эвклидийн радиусууд үүсгэх ---
NUM_RINGS = 9
step = r0                              # эхний илэрсэн радиусыг алхам болгоно
Rmax = int(0.48 * min(H, W))           # зурагны хүрээнээс дотогш
edges = np.arange(r0, Rmax + step, step)
edges = edges[:NUM_RINGS + 1]          # 10 цагираг байхаар хязгаарлана
ring_scores = list(np.linspace(9, 1, NUM_RINGS).round().astype(int))  # 9–1, доторх нь 10 болно

print(f"Base step = {step}")
print(f"Computed radii (Euclidean): {edges}")
print(f"Scores per ring: {ring_scores} + center=10")

# --- Зураг дээр төв ба тойргуудыг зурах ---
ann = rgb.copy()
cv2.drawMarker(ann, center, (255, 0, 0), cv2.MARKER_CROSS, 24, 2)

for r in edges:
    cv2.circle(ann, center, int(r), (0, 255, 0), 1)

plt.figure(figsize=(8, 8))
plt.imshow(ann)
plt.title("Rings (first inner circle = 10 points)")
plt.axis("off")
plt.show()
```

## Cell 23

```python
import math
import pandas as pd

rows = []
total_score = 0

for idx, dot in enumerate(red_dots, start=1):
    x, y = dot['center']
    r = math.sqrt((x - center[0])**2 + (y - center[1])**2)

    # --- Оноо тооцох ---
    if r < edges[0]:
        score = 10  # хамгийн дотор тойрог
    else:
        score = 0
        for i in range(len(edges) - 1):
            if edges[i] <= r < edges[i + 1]:
                score = int(ring_scores[i])
                break

    total_score += score

    rows.append({
        "idx": idx,
        "cx": x,
        "cy": y,
        "dist": round(r, 2),
        "score": score,
        "color": "red"
    })

df = pd.DataFrame(rows)
display(df)
print(f"Total score: {total_score} | center={center} | edges={np.round(edges,1).tolist()}")
```

