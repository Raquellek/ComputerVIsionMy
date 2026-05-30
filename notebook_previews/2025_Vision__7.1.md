# 2025_Vision/7.1.ipynb

Source notebook: [`2025_Vision/7.1.ipynb`](../2025_Vision/7.1.ipynb)

## Cell 1

```python
%matplotlib inline

import cv2
from matplotlib import pyplot as plt
import numpy as np

# Зургийг уншиж RGB болгох
image = cv2.imread('Dropped Image.png')
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(10, 8))
plt.imshow(image_rgb)
plt.title('Original Target Image')
plt.axis('off')
plt.show()
```

## Cell 2

```python
import cv2
import matplotlib.pyplot as plt
import os

image_path = '/home/margd/Vision/Dropped Image.png'
if not os.path.exists(image_path):
    print(f"File not found: {image_path}")
else:
    image = cv2.imread(image_path)
    if image is None:
        print("Failed to load image with OpenCV.")
    else:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        plt.figure(figsize=(8, 8))
        plt.imshow(image_rgb)
        plt.axis('off')  # Hide axes if desired
        plt.show()
  

# Display original image
plt.figure(figsize=(8, 8))
plt.imshow(image_rgb)
plt.title('Original Image')
plt.show()

# Convert to HSV for color detection (target red points)
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# Define red color range in HSV (adjust if points are blue: lower_blue=np.array([100,100,100]), upper_blue=np.array([130,255,255]))
lower_red1 = np.array([0, 100, 100])
upper_red1 = np.array([10, 255, 255])
lower_red2 = np.array([170, 100, 100])
upper_red2 = np.array([180, 255, 255])

mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
mask = mask1 + mask2  # Combine masks for full red range

# Find contours (potential points)
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Filter small contours (noise) and get centers
points = []
min_area = 5  # Minimum area for a point (adjust based on dot size)
for cnt in contours:
    area = cv2.contourArea(cnt)
    if area > min_area:
        M = cv2.moments(cnt)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            points.append((cx, cy))
            # Draw circle on original for visualization
            cv2.circle(image_rgb, (cx, cy), 3, (0, 255, 0), -1)

# Print detected points
print("Detected Red Point Coordinates (x, y in pixels):")
for i, point in enumerate(points, 1):
    print(f"Point {i}: {point}")

# Compute bounding box (template)
if points:
    x_coords, y_coords = zip(*points)
    x1, y1 = min(x_coords), min(y_coords)
    x2, y2 = max(x_coords), max(y_coords)
    print(f"\nBounding Box (x1, y1, x2, y2): ({x1}, {y1}, {x2}, {y2})")
    # Draw bounding box
    cv2.rectangle(image_rgb, (x1, y1), (x2, y2), (255, 0, 0), 2)
else:
    print("No red points detected. Adjust color range if points are blue/other color.")

# Show processed image with detections
plt.figure(figsize=(8, 8))
plt.imshow(image_rgb)
plt.title('Detected Points and Bounding Box')
plt.show()
```

## Cell 3

```python
# Саарал зураг болгох
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Тойргийн ирмэгийг илрүүлэх
edges = cv2.Canny(gray, 50, 150)

# Morphology Closing хийх
kernel = np.ones((9,9), np.uint8)  # Kernel matrix (5x5)
closing = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)  # Closing оператор

# Морфологийн операци - дилатион (томруулах)
kernel = np.ones((3, 3), np.uint8)
dilated = cv2.dilate(closing, kernel, iterations=2)
    
plt.figure(figsize=(15, 5))
plt.subplot(1, 4, 1)
plt.imshow(gray, cmap='gray')
plt.title('Gray Image')
plt.axis('off')

plt.subplot(1, 4, 2)
plt.imshow(edges, cmap='gray')
plt.title('Edges')
plt.axis('off')

plt.subplot(1, 4, 3)  # Эхний subplot
plt.imshow(closing, cmap='gray')
plt.title("Morphology Closing-ийн Үр Дүн")
plt.axis('off')

plt.subplot(1, 4, 4)
plt.imshow(dilated, cmap='gray')
plt.title('Dilated Edges (Morphology)')
plt.axis('off')
plt.show()
```

## Cell 4

```python
# HSV өнгөний орон зайд шилжүүлэх
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# Улаан өнгийн хязгаар тогтоох (2 хэсэгт - улаан нь HSV-д 0 ба 180 орчимд байдаг)
lower_red1 = np.array([0, 100, 100])
upper_red1 = np.array([10, 255, 255])
lower_red2 = np.array([160, 100, 100])
upper_red2 = np.array([180, 255, 255])

# Улаан өнгийн маск үүсгэх
mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
red_mask = cv2.bitwise_or(mask1, mask2)

# Морфологийн операци - дуу чимээг арилгах
kernel = np.ones((5, 5), np.uint8)
red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)
red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)

plt.figure(figsize=(10, 8))
plt.imshow(red_mask, cmap='gray')
plt.title('Red Dots Mask')
plt.axis('off')
plt.show()

# Contour олох
contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Улаан цэгүүдийн мэдээлэл хадгалах
red_dots = []

image_with_boxes = image_rgb.copy()

for contour in contours:
    area = cv2.contourArea(contour)
    if area > 20:  # Хэт жижиг дуу чимээг үл хэрэгсэх
        x, y, w, h = cv2.boundingRect(contour)
        center_x = x + w // 2
        center_y = y + h // 2
        
        red_dots.append({
            'bbox': (x, y, w, h),
            'center': (center_x, center_y),
            'area': area
        })
        
        # Bounding box зурах
        cv2.rectangle(image_with_boxes, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.circle(image_with_boxes, (center_x, center_y), 3, (0, 255, 0), -1)

plt.figure(figsize=(10, 8))
plt.imshow(image_with_boxes)
plt.title(f'Red Dots with Bounding Boxes (Found {len(red_dots)} dots)')
plt.axis('off')
plt.show()

print(f"\nОлдсон улаан цэгийн тоо: {len(red_dots)}")
```

## Cell 5

```python
# Байны төвийг зурагны дундаас
center = (gray.shape[1]//2, gray.shape[0]//2)
cx, cy = center

def radial_edges_from_profile(gray, center, target_rings=10):
    H, W = gray.shape[:2]
    cx, cy = center
    Rmax = int(0.65 * min(H, W))
    thetas = np.linspace(0, 2*np.pi, 720, endpoint=False)
    prof = np.zeros(Rmax, dtype=np.float32)

    for th in thetas:
        cos_t, sin_t = np.cos(th), np.sin(th)
        rs = np.arange(0, Rmax, dtype=np.float32)
        xs = np.clip(cx + rs*cos_t, 0, W-1).astype(np.int32)
        ys = np.clip(cy + rs*sin_t, 0, H-1).astype(np.int32)
        vals = gray[ys, xs].astype(np.float32)
        grad = np.abs(np.diff(vals, prepend=vals[:1]))
        prof += grad
    prof /= len(thetas)

    prof_s = cv2.GaussianBlur(prof.reshape(-1,1), (1,0), 2).ravel()

    peaks = []
    for r in range(2, Rmax-2):
        if prof_s[r] > prof_s[r-1] and prof_s[r] > prof_s[r+1]:
            peaks.append((prof_s[r], r))

    if not peaks:
        inner, outer = int(0.05*min(H,W)), int(0.55*min(H,W))
        return np.linspace(inner, outer, target_rings+1)

    peaks = sorted(peaks, key=lambda x: x[1])
    kept = []
    for val, r in peaks:
        if not kept or r - kept[-1][1] >= 5:
            kept.append((val, r))

    want = target_rings + 1
    if len(kept) >= want:
        idx = np.linspace(0, len(kept)-1, want).round().astype(int)
        edges = np.array([kept[i][1] for i in idx], dtype=np.float32)
    else:
        base = np.array([k[1] for k in kept], dtype=np.float32)
        edges = np.interp(np.linspace(0, len(base)-1, want),
                          np.arange(len(base)), base)

    return edges

# Тойргийн радиусуудыг олж авах
edges = radial_edges_from_profile(gray, center, target_rings=10)
NUM_RINGS = len(edges) - 1
ring_scores = list(np.linspace(10, 1, NUM_RINGS).round().astype(int))

print(f"Detected Edges (radii): {edges}")
print(f"Ring scores: {ring_scores}")

# Зураг дээр тэмдэглэх
ann = rgb.copy()
cv2.drawMarker(ann, (cx,cy), (0,255,0), cv2.MARKER_CROSS, 24, 2)
for r in edges:
    cv2.circle(ann, (cx,cy), int(r), (0,255,0), 1)

plt.figure(figsize=(8,8))
plt.imshow(ann)
plt.title('Detected Rings')
plt.axis('off')
plt.show()
```

## Cell 6

```python
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RED1  = (np.array([0,   70, 50]),  np.array([10, 255, 255]))
RED2  = (np.array([170, 70, 50]),  np.array([180,255, 255]))

MIN_AREA = 50
MORPH_K  = (7,7)
DRAW_DEBUG_RINGS = True

def build_marker_mask(hsv):
    m_red = cv2.inRange(hsv, *RED1) | cv2.inRange(hsv, *RED2)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, MORPH_K)
    m = cv2.morphologyEx(m_red, cv2.MORPH_CLOSE, k, iterations=2)
    m = cv2.dilate(m, k, iterations=1)
    return m, m_red

def contour_centroid(cnt, default_xy):
    M = cv2.moments(cnt)
    if M['m00'] > 0:
        return (M['m10']/M['m00'], M['m01']/M['m00'])
    return default_xy

def detect_crosshair_center(gray):
    g = cv2.GaussianBlur(gray, (3,3), 0.5)
    edges = cv2.Canny(g, 50, 150, apertureSize=3, L2gradient=True)
    H, W = gray.shape[:2]

    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=120,
                            minLineLength=int(0.4*min(H,W)), maxLineGap=10)
    if lines is None:
        return None

    vertical, horizontal = [], []
    for x1,y1,x2,y2 in lines[:,0]:
        dx, dy = x2-x1, y2-y1
        if abs(dx) < abs(dy)*0.2:
            vertical.append((x1,y1,x2,y2))
        elif abs(dy) < abs(dx)*0.2:
            horizontal.append((x1,y1,x2,y2))

    if not vertical or not horizontal:
        return None

    def avg_line(L):
        L = sorted(L, key=lambda t: (t[2]-t[0])**2+(t[3]-t[1])**2, reverse=True)[:5]
        return np.mean(np.array(L), axis=0)

    vx1,vy1,vx2,vy2 = avg_line(vertical)
    hx1,hy1,hx2,hy2 = avg_line(horizontal)

    if abs(vx2-vx1) < 1e-6:
        x_v = vx1
    else:
        x_v = 0.5*(vx1+vx2)

    if abs(hy2-hy1) < 1e-6:
        y_h = hy1
    else:
        y_h = 0.5*(hy1+hy2)

    cx, cy = int(round(x_v)), int(round(y_h))
    if 0 <= cx < W and 0 <= cy < H:
        return (cx, cy)
    return None

def radial_edges_from_profile(gray, center, target_rings=10):
    H,W = gray.shape[:2]
    cx, cy = center
    Rmax = int(0.65 * min(H,W))

    thetas = np.linspace(0, 2*np.pi, 720, endpoint=False)

    prof = np.zeros(Rmax, dtype=np.float32)
    for th in thetas:
        cos_t, sin_t = np.cos(th), np.sin(th)
        rs = np.arange(0, Rmax, dtype=np.float32)
        xs = np.clip(cx + rs*cos_t, 0, W-1).astype(np.int32)
        ys = np.clip(cy + rs*sin_t, 0, H-1).astype(np.int32)
        vals = gray[ys, xs].astype(np.float32)
        grad = np.abs(np.diff(vals, prepend=vals[:1]))
        prof += grad
    prof /= len(thetas)

    prof_s = cv2.GaussianBlur(prof.reshape(-1,1), (1,0), 2).ravel()

    peaks = []
    for r in range(2, Rmax-2):
        if prof_s[r] > prof_s[r-1] and prof_s[r] > prof_s[r+1]:
            peaks.append((prof_s[r], r))
    if not peaks:
        inner, outer = int(0.05*min(H,W)), int(0.55*min(H,W))
        return np.linspace(inner, outer, target_rings+1)

    peaks = sorted(peaks, key=lambda x: x[1])
    kept = []
    for val, r in peaks:
        if not kept or r - kept[-1][1] >= 5:
            kept.append((val, r))

    want = target_rings + 1
    if len(kept) >= want:
        idx = np.linspace(0, len(kept)-1, want).round().astype(int)
        edges = np.array([kept[i][1] for i in idx], dtype=np.float32)
    else:
        base = np.array([k[1] for k in kept], dtype=np.float32)
        edges = np.interp(np.linspace(0, len(base)-1, want),
                          np.arange(len(base)), base)

    return edges

def score_from_distance(d, edges, ring_scores):
    i = np.searchsorted(edges, d, side='right') - 1
    if i < 0: i = 0
    if i >= len(ring_scores): return 0
    return int(ring_scores[i])

def normalize_ring_scores(n_rings, hi=10, lo=1):
    if n_rings<=0: return []
    return list(np.linspace(hi, lo, n_rings).round().astype(int))

if __name__ == "__main__":  # Засварласан
    candidates = ["/home/margd/Vision/Dropped Image.png"]
    img_path = next((p for p in candidates if os.path.exists(p)), None)
    assert img_path is not None, "Image not found."

    bgr = cv2.imread(img_path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    H,W = gray.shape[:2]

    center = detect_crosshair_center(gray)
    if center is None:
        blur = cv2.GaussianBlur(gray, (9,9), 1.5)
        circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=40,
                                   param1=100, param2=60,
                                   minRadius=int(0.05*min(H,W)),
                                   maxRadius=int(0.55*min(H,W)))
        if circles is not None:
            C = np.round(circles[0]).astype(int)
            center = (int(np.median(C[:,0])), int(np.median(C[:,1])))
        else:
            center = (W//2, H//2)
    cx, cy = center

    target_rings = 10
    edges = radial_edges_from_profile(gray, center, target_rings=target_rings)
    NUM_RINGS = len(edges)-1
    ring_scores = normalize_ring_scores(NUM_RINGS, hi=10, lo=1)

    mask, mask_red = build_marker_mask(hsv)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    ann = rgb.copy()
    cv2.drawMarker(ann, (int(cx), int(cy)), (0,255,0), cv2.MARKER_CROSS, 24, 2)
    total = 0
    rows = []; idx=1

    for c in contours:
        area = cv2.contourArea(c)
        if area < MIN_AREA:
            continue
        x,y,w,h = cv2.boundingRect(c)
        cxc,cyc = contour_centroid(c, (x+w/2.0, y+h/2.0))
        d = float(np.hypot(cxc-cx, cyc-cy))
        sc = score_from_distance(d, edges, ring_scores)
        total += sc

        is_red = np.any(mask_red[max(0,y):min(H,y+h), max(0,x):min(W,x+w)]>0)
        color_name = "red" if is_red else "blue"
        box_col = (255,0,0) if color_name=="blue" else (0,0,255)

        rows.append(dict(idx=idx, x1=int(x),y1=int(y),x2=int(x+w),y2=int(y+h),
                         cx=float(cxc),cy=float(cyc),dist=d,score=int(sc),color=color_name))
        cv2.rectangle(ann, (x,y), (x+w,y+h), box_col, 2)
        cv2.putText(ann, f"#{idx}: {sc}", (x, max(0,y-6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_col, 2, cv2.LINE_AA)
        idx+=1

    if DRAW_DEBUG_RINGS and NUM_RINGS>0:
        for i in range(NUM_RINGS+1):
            r = int(round(edges[i]))
            if r>0:
                cv2.circle(ann, (cx,cy), r, (0,255 if i%2==0 else 180,0), 1)

    df = pd.DataFrame(rows).sort_values("idx")
    print(df if not df.empty else "No markers found.")
    print(f"Total score: {total} | center=({cx},{cy}) | edges={np.round(edges,1).tolist()} | ring_scores={ring_scores}")

    plt.figure(figsize=(8,8))
    plt.imshow(ann); plt.axis('off'); plt.title(f"Total: {total}")
    plt.show()
```

## Cell 7

```python
# --- Тойргууд илрүүлэх ---
blur = cv2.medianBlur(gray, 5)
circles = cv2.HoughCircles(
    blur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=30,
    param1=100, param2=50, minRadius=10, maxRadius=int(0.6 * min(gray.shape))
)

if circles is not None:
    C = np.uint16(np.around(circles[0]))
    # Радиусуудыг эрэмбэлэх
    radii = sorted([r for _, _, r in C])
    print("✅ Илэрсэн радиусууд:", radii)
else:
    print("⚠️ Илэрсэн тойрог алга, анхны утга ашиглана.")
    radii = [30]  # fallback

# --- 🔹 Эвклидийн аргаар радиус үүсгэх ---
H, W = gray.shape[:2]
cx, cy = cx, cy               # Байны төвийг зурагны дунд гэж авна
NUM_RINGS = 9                         # Тойргийн тоо
Rmin = radii[0] if len(radii) > 0 else 30
step = Rmin                            # анхны радиусыг алхам гэж үзье
Rmax = int(0.48 * min(H, W))           # хамгийн гадна радиус (зурагны хүрээнээс дотогш)
edges = np.arange(Rmin, Rmax + step, step)
edges = edges[:NUM_RINGS + 1]          # 10 тойрог байхаар хязгаарлах

ring_scores = list(np.linspace(10, 1, NUM_RINGS).round().astype(int))

print(f"Base step = {step}")
print(f"Computed radii (Euclidean): {edges}")
print(f"Scores: {ring_scores}")

# --- 🔹 Зураг дээр төв ба тойргуудыг зурах ---
ann = rgb.copy()
cv2.drawMarker(ann, (cx, cy), (255, 0, 0), cv2.MARKER_CROSS, 24, 2)

for r in edges:
    cv2.circle(ann, (cx, cy), int(r), (0, 255, 0), 1)

plt.figure(figsize=(8, 8))
plt.imshow(ann)
plt.title("Rings (based on first detected radius + Euclidean spacing)")
plt.axis("off")
plt.show()
```

