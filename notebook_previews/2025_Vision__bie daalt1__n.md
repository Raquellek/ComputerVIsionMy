# 2025_Vision/bie daalt1/n.ipynb

Source notebook: [`2025_Vision/bie daalt1/n.ipynb`](../2025_Vision/bie daalt1/n.ipynb)

### Scanning

## Cell 2

```python
import numpy as np
import cv2
import matplotlib.pyplot as plt
import imutils
from imutils.perspective import order_points  # new import
from pathlib import Path
```

## Cell 3

```python

def resizer(image,width=500):
    # get widht and height
    h,w,c = image.shape
    
    height = int((h/w)* width )
    size = (width,height)
    image = cv2.resize(image,(width,height))
    return image, size

def warp_to_size(image, source_points, target_size=(2480, 3508)):
    """Perspective-warp `image` so that `source_points` map to an A4-sized canvas."""
    ordered_points = order_points(source_points.astype("float32"))
    dst_w, dst_h = target_size
    destination = np.array([
        [0, 0],
        [dst_w - 1, 0],
        [dst_w - 1, dst_h - 1],
        [0, dst_h - 1]
    ], dtype="float32")

    matrix = cv2.getPerspectiveTransform(ordered_points, destination)
    return cv2.warpPerspective(image, matrix, (dst_w, dst_h))


def document_scanner(image, target_size=(2480, 3508)):
    img_re,size = resizer(image)
    detail = cv2.detailEnhance(img_re,sigma_s = 20, sigma_r = 0.15)
    gray = cv2.cvtColor(detail,cv2.COLOR_BGR2GRAY) # GRAYSCALE IMAGE
    blur = cv2.GaussianBlur(gray,(5,5),0)
    # edge detect
    edge_image = cv2.Canny(blur,75,200)
    # morphological transform
    kernel = np.ones((5,5),np.uint8)
    dilate = cv2.dilate(edge_image,kernel,iterations=1)
    closing = cv2.morphologyEx(dilate,cv2.MORPH_CLOSE,kernel)

    # find the contours
    contours , hire = cv2.findContours(closing,
                                       cv2.RETR_LIST,
                                       cv2.CHAIN_APPROX_SIMPLE)

    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    for contour in contours:
        peri = cv2.arcLength(contour,True)
        approx = cv2.approxPolyDP(contour,0.02*peri, True)

        if len(approx) == 4:
            four_points = np.squeeze(approx)
            break

    cv2.drawContours(img_re,[four_points],-1,(0,255,0),3)

    # find four points for original image
    multiplier = image.shape[1] / size[0]
    four_points_orig = four_points * multiplier
    four_points_orig = four_points_orig.astype(int)
    
    wrap_image = warp_to_size(image, four_points_orig, target_size=target_size)
    return wrap_image, four_points_orig, img_re, closing
```

## Cell 4

```python
IMAGE_PATH = Path("/home/margd/Vision/bie daalt1/bie daalt1/1.jpg")
img = cv2.imread(str(IMAGE_PATH)) 
wrpimg, points, cnt_img, edgeimg = document_scanner(img)
```

## Cell 5

```python
plt.figure(figsize=(12,8))
plt.subplot(2,2,1)
plt.title("Original Image")
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.subplot(2,2,2)  
plt.title("Contour Image")  
plt.imshow(cv2.cvtColor(cnt_img, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.subplot(2,2,3)  
plt.title("Edge Image")  
plt.imshow(edgeimg, cmap='gray')
plt.axis('off')
plt.subplot(2,2,4)  
plt.title("Warped Image")  
plt.imshow(cv2.cvtColor(wrpimg, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.tight_layout()
plt.show()
```

### image processing

## Cell 7

```python
wrap = wrpimg.copy()  # оролтын зургийг хадгалах сайн зуршил

# 1) Grayscale
gray = cv2.cvtColor(wrap, cv2.COLOR_BGR2GRAY)

bg = cv2.medianBlur(gray, 121)

div = cv2.divide(gray, bg, scale=255)
# 2) Гэрэл-сүүдрийн ялгааг сайжруулах (CLAHE)
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
gray_c = clahe.apply(div)

# 3) Дуу/зернийг дарж, ирмэгээ хадгалах
#    - Gaussian: ерөнхий тохиолдолд
#    - Bilateral: тэмдэглэсэн (балласан) жижиг деталь хадгалмаар бол
blur = cv2.GaussianBlur(gray_c, (5,5), 0)
# blur = cv2.bilateralFilter(gray_c, d=7, sigmaColor=50, sigmaSpace=50)

# 5) Otsu-г давхар шалгалтаар авцалдуулах (зарим зурагт илүү цэвэр гарна)
_, thr_otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
```

## Cell 8

```python
plt.figure(figsize=(10,14))
plt.subplot(2,2,1)
plt.title("Grayscale")
plt.imshow(gray, cmap='gray')
plt.subplot(2,2,2)
plt.title("Background Removed")
plt.imshow(div, cmap='gray')
plt.subplot(2,2,3)
plt.title("CLAHE Applied")
plt.imshow(gray_c, cmap='gray')
plt.subplot(2,2,4)
plt.title("Final Thresholded")  
plt.imshow(thr_otsu, cmap='gray')
plt.show()
 
```

### Finding Countour

## Cell 10

```python
import cv2, numpy as np
from itertools import combinations

# --- NEW: div-г найдвартай нэг-суваг uint8 болгох туслах ---
def ensure_gray_u8(im):
    if im is None:
        raise ValueError("Input image is None")
    if im.ndim == 3:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    if im.dtype != np.uint8:
        im = cv2.normalize(im, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return im

# ====== ЭНДЭЭС ЭХЛЭН div-ийг ШУУД ашиглана ======
img_gray = ensure_gray_u8(div.copy())          # << GRAY оролт
H, W = img_gray.shape[:2]

# ---------- 1) Binary + morphology ----------
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
g = clahe.apply(img_gray)
g = cv2.GaussianBlur(g, (5,5), 0)
_, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k3, iterations=3)
bw = cv2.dilate(bw, k3, iterations=1)

# ---------- 2) Contours (outer only) ----------
cnts, hier = cv2.findContours(bw, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
hier = hier[0] if hier is not None else None

loose_cands = []
cands = []
for i, c in enumerate(cnts):
    if hier is None or hier[i][3] != -1:   # зөвхөн outer
        continue
    has_child = (hier[i][2] != -1)         # inner hole байна уу?
    x,y,w,h = cv2.boundingRect(c)
    if w<8 or h<8: 
        continue
    ar = w/float(h)
    A  = cv2.contourArea(c)
    area_ratio = A/(w*h + 1e-6)            # ring бол ихэнхдээ 0.05–0.35

    if 0.60 <= ar <= 1.40:
        loose_cands.append((x,y,w,h))
    if (0.70 <= ar <= 1.30) and has_child and (0.04 <= area_ratio <= 0.40):
        cands.append((x,y,w,h))

# ---------- 3) Робаст хэмжээ (median ± 40%) ----------
# ---------- 3) Робаст хэмжээ (median ± 40%) ----------
W_arr = np.array([w for x,y,w,h in cands])
H_arr = np.array([h for x,y,w,h in cands])

if W_arr.size == 0:
    W_arr = np.array([20])
if H_arr.size == 0:
    H_arr = np.array([20])

w_med, h_med = np.median(W_arr), np.median(H_arr)
w_lo, w_hi = 0.6*w_med, 1.4*w_med
h_lo, h_hi = 0.6*h_med, 1.4*h_med
cands = [(x,y,w,h) for (x,y,w,h) in cands if (w_lo<=w<=w_hi and h_lo<=h<=h_hi)]

# ---------- 4) Densest 80% x-range-ээр хажуугийн панелийг хаях ----------
def densest_x_interval(centers_x, bins, mass=0.75):
    centers_x = np.asarray(centers_x, float)
    if centers_x.size == 0:
        return (0.0, float(W))
    hist, edges = np.histogram(centers_x, bins=bins)
    total = hist.sum()
    if total == 0: return (edges[0], edges[-1])
    target = mass * total
    best_len, best_i, best_j = None, 0, len(hist)
    s, i = 0, 0
    for j in range(len(hist) + 1):
        if j > 0: s += hist[j-1]
        while s - (hist[i] if i<j else 0) >= target and i < j:
            s -= hist[i]; i += 1
        if s >= target and (best_len is None or (j-i) < best_len):
            best_len, best_i, best_j = (j-i), i, j
    return float(edges[best_i]), float(edges[best_j])

def densest_interval(vals, bins, mass=0.98):
    vals = np.asarray(vals, float)
    hist, edges = np.histogram(vals, bins=bins)
    total = hist.sum()
    if total == 0: return (edges[0], edges[-1])
    target = mass*total
    best_len=None; best_i=0; best_j=len(hist)
    s=0; i=0
    for j in range(len(hist)+1):
        if j>0: s += hist[j-1]
        while s - (hist[i] if i<j else 0) >= target and i<j:
            s -= hist[i]; i += 1
        if s >= target and (best_len is None or (j-i) < best_len):
            best_len = (j-i); best_i, best_j = i, j
    return float(edges[best_i]), float(edges[best_j])

centers_x = np.array([x + w/2 for (x,y,w,h) in cands], float)
bins = max(20, W//80)
x_min, x_max = densest_x_interval(centers_x, bins=bins, mass=0.80)
cands = [(x,y,w,h) for (x,y,w,h) in cands if (x + w/2) >= x_min and (x + w/2) <= x_max]

# ---- Y-нэгжийн нягт интервал + PAD
centers_y = np.array([y + h/2 for (x,y,w,h) in cands], float)
y_bins = max(20, H//60)
y_min, y_max = densest_interval(centers_y, bins=y_bins, mass=0.78)
Hc = np.array([h for (_,y,_,h) in cands], float)
h_med = np.median(Hc) if Hc.size else 20
pad = int(max(12, 4.0*h_med))
y_min -= pad; y_max += pad
cands = [(x,y,w,h) for (x,y,w,h) in cands if (y + h/2) >= y_min and (y + h/2) <= y_max]

# --- KMeans-ээс өмнө: хоосорвол сул шүүлтээр сэргээ
def ensure_candidates(cands, loose_cands, img_shape, y_mass=0.90, x_mass=0.80):
    if len(cands) > 0: return cands
    if len(loose_cands) == 0: return []
    Wl = np.array([w for x,y,w,h in loose_cands]); 
    Hl = np.array([h for x,y,w,h in loose_cands])
    w_med = np.median(Wl); h_med = np.median(Hl)
    tmp = [(x,y,w,h) for (x,y,w,h) in loose_cands
           if 0.65 <= (w/float(h)) <= 1.35
           and (0.55*w_med) <= w <= (1.45*w_med)
           and (0.55*h_med) <= h <= (1.45*h_med)]
    if len(tmp) == 0: tmp = loose_cands[:]
    cy = np.array([y + h/2 for (x,y,w,h) in tmp], float)
    y_bins = max(20, img_shape[0]//80)
    y_min, y_max = densest_interval(cy, bins=y_bins, mass=y_mass)
    tmp = [(x,y,w,h) for (x,y,w,h) in tmp if y + h/2 >= y_min and y + h/2 <= y_max]
    cx = np.array([x + w/2 for (x,y,w,h) in tmp], float)
    x_bins = max(20, img_shape[1]//80)
    x_min, x_max = densest_x_interval(cx, bins=x_bins, mass=x_mass)
    tmp = [(x,y,w,h) for (x,y,w,h) in tmp if x + w/2 >= x_min and x + w/2 <= x_max]
    return tmp

cands = ensure_candidates(cands, loose_cands, (H,W), y_mass=0.99, x_mass=0.78)

print(f"[DEBUG] candidates before KMeans: {len(cands)}")
if len(cands) < 2:
    raise RuntimeError("Кандидат дөрвөлжин олдсонгүй. Threshold/morph/mass параметраа сулруул.")

# ---------- 5) KMeans(2) over X centers ----------
Xc = np.array([x+w/2 for x,y,w,h in cands], np.float32).reshape(-1,1)
m1, m2 = float(Xc.min()), float(Xc.max())
for _ in range(20):
    d1 = np.abs(Xc - m1); d2 = np.abs(Xc - m2)
    lab = (d2 < d1).astype(np.int32).ravel()
    if np.any(lab==0): m1 = float(Xc[lab==0].mean())
    if np.any(lab==1): m2 = float(Xc[lab==1].mean())
if m1 > m2: lab = 1 - lab
cols = {0:[], 1:[]}
for (box, l) in zip(cands, lab):
    cols[int(l)].append(box)
for c in cols:
    cols[c].sort(key=lambda b:(b[1], b[0]))

# ---------- 6) Group rows → split 10→5+5 → equal spacing + recover ----------
def passes_equal_spacing(row, tol=0.30):
    if len(row) != 5: return False
    centers = np.array([x + w/2 for x,_,w,_ in row], float)
    gaps = np.diff(centers)
    g = gaps.mean()
    return np.all(np.abs(gaps - g) <= tol * g)

def best_equal_spaced_subset(row, tol=0.24):
    row = sorted(row, key=lambda b: b[0])
    if len(row) <= 5:
        return row if (len(row)==5 and passes_equal_spacing(row, tol)) else row[:5]
    best, best_score = None, 1e9
    for comb in combinations(row, 5):
        centers = np.array([x + w/2 for x,_,w,_ in comb], float)
        gaps = np.diff(centers)
        mu = gaps.mean(); sigma = gaps.std()
        score = sigma / (mu + 1e-6)
        if np.all(np.abs(gaps - mu) <= tol * mu) and score < best_score:
            best, best_score = list(comb), score
    if best is None:
        for comb in combinations(row, 5):
            centers = np.array([x + w/2 for x,_,w,_ in comb], float)
            gaps = np.diff(centers)
            mu = gaps.mean(); sigma = gaps.std()
            score = sigma / (mu + 1e-6)
            if score < best_score:
                best, best_score = list(comb), score
    return sorted(best, key=lambda b: b[0])

def group_rows(boxes):
    if not boxes: return []
    med_h = np.median([h for _,_,_,h in boxes])
    tol = int(max(6, 0.90*med_h))
    rows, cur = [], [boxes[0]]
    for b in boxes[1:]:
        if abs(b[1]-cur[-1][1]) <= tol:
            cur.append(b)
        else:
            rows.append(sorted(cur, key=lambda t:t[0]))
            cur = [b]
    rows.append(sorted(cur, key=lambda t:t[0]))
    return rows

def recover_to_5(row, w_med, h_med, all_candidates, tol=0.25):
    row = sorted(row, key=lambda b: b[0])
    centers = [x + w/2 for x,_,w,_ in row]
    g = np.median(np.diff(centers)) if len(row) >= 2 else w_med*2.2
    c0 = centers[0]
    target_centers = [c0 + k*g for k in range(5)]
    filled = set(map(tuple, row))
    for tc in target_centers:
        best = None; bestd = 1e9
        for (x,y,w,h) in list(all_candidates):
            if (x,y,w,h) in filled: 
                continue
            cx = x + w/2
            dx = abs(cx - tc); dy = abs(y - row[0][1])
            if dx < 1.4*w_med and dy < 1.2*h_med and dx < bestd:
                best, bestd = (x,y,w,h), dx
        if best is not None:
            filled.add(best)
        if len(filled) >= 5:
            break
    row5 = sorted(list(filled), key=lambda b: b[0])[:5]
    return row5 if passes_equal_spacing(row5, tol) else row5


def split_10_to_5_5(row):
    if len(row) <= 6: return [row]
    centers = [x+w/2 for x,_,w,_ in row]
    gaps = np.diff(centers)
    cut = int(np.argmax(gaps))
    return [row[:cut+1], row[cut+1:]]

all_rows = []
for c in (0,1):
    all_rows.extend(group_rows(cols[c]))

final_rows = []
loose_pool = set(loose_cands)
for r in all_rows:
    for part in split_10_to_5_5(r):
        part = sorted(part, key=lambda b:b[0])
        if len(part) >= 6:
            r5 = best_equal_spaced_subset(part, tol=0.20)
            final_rows.append(r5)
        elif len(part) == 5:
            if not passes_equal_spacing(part, tol=0.20):
                part = best_equal_spaced_subset(part, tol=0.25)
            final_rows.append(part)
        elif 3 <= len(part) < 5:
            r5 = recover_to_5(part, w_med, h_med, loose_pool, tol=0.25)
            final_rows.append(r5)

final_rows = [r for r in final_rows if len(r)==5 and passes_equal_spacing(r, tol=0.22)]

if len(final_rows) < 50:
    extra = int(1.0*h_med)
    y_min2, y_max2 = y_min - extra, y_max + extra
    extra_cands = [(x,y,w,h) for (x,y,w,h) in loose_cands
                   if (y + h/2) >= y_min2 and (y + h/2) <= y_max2 and
                      0.65 <= w/float(h) <= 1.35]
    if extra_cands:
        Xc2 = np.array([x+w/2 for x,y,w,h in extra_cands], np.float32).reshape(-1,1)
        m1, m2 = float(Xc2.min()), float(Xc2.max())
        for _ in range(12):
            d1 = np.abs(Xc2 - m1); d2 = np.abs(Xc2 - m2)
            lab2 = (d2 < d1).astype(np.int32).ravel()
            if np.any(lab2==0): m1 = float(Xc2[lab2==0].mean())
            if np.any(lab2==1): m2 = float(Xc2[lab2==1].mean())
        if m1 > m2: lab2 = 1 - lab2
        cols2 = {0:[],1:[]}
        for (box,l) in zip(extra_cands, lab2): cols2[int(l)].append(box)
        for c in cols2:
            cols2[c].sort(key=lambda b:(b[1],b[0]))
        add_rows = []
        for c in (0,1):
            add_rows.extend(group_rows(cols2[c]))
        for r in add_rows:
            r = sorted(r, key=lambda b:b[0])
            if len(r) >= 5:
                r5 = best_equal_spaced_subset(r, tol=0.24)
                if len(r5)==5 and passes_equal_spacing(r5, tol=0.24):
                    final_rows.append(r5)

if len(final_rows) > 50:
    final_rows = sorted(final_rows, key=lambda row: np.median([y for x,y,_,_ in row]))[:50]

bubbles = [b for r in final_rows for b in r]
print(f"[FINAL] rows: {len(final_rows)} (target 50)")
print(f"[FINAL] bubbles: {len(bubbles)} (target 250)")

# ---------- 7) Visualize ----------
vis = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)  # << GRAY-ийг BGR болгож байгаад зурна
for i,(x,y,w,h) in enumerate(bubbles,1):
    cv2.rectangle(vis,(x,y),(x+w,y+h),(0,255,0),2)
    cv2.putText(vis,str(i),(x,y-4),cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,0,255),1)

plt.figure(figsize=(10,14))
plt.title("Detected Bubbles")  
plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.show()
```

### Sorting countour

## Cell 12

```python
# ---------- A) Мөрүүдийг зүүн/баруун багана болгон салгах ----------
def split_rows_into_columns(rows):
    # мөрийн дундаж x
    row_centers_x = np.array([np.mean([x+w/2 for x,y,w,h in r]) for r in rows], dtype=np.float32).reshape(-1,1)
    # 2-means (гар хийц – хурдан)
    m1, m2 = float(row_centers_x.min()), float(row_centers_x.max())
    for _ in range(12):
        d1 = np.abs(row_centers_x - m1); d2 = np.abs(row_centers_x - m2)
        lab = (d2 < d1).astype(np.int32).ravel()
        if np.any(lab==0): m1 = float(row_centers_x[lab==0].mean())
        if np.any(lab==1): m2 = float(row_centers_x[lab==1].mean())
    if m1 > m2: lab = 1 - lab  # 0=zuun, 1=baruun

    left_rows  = [r for r,l in zip(rows, lab) if l==0]
    right_rows = [r for r,l in zip(rows, lab) if l==1]
    # y-гаар сортлоно
    def row_y(r): return np.median([y for x,y,_,_ in r])
    left_rows.sort(key=row_y)
    right_rows.sort(key=row_y)
    return left_rows, right_rows

left_rows, right_rows = split_rows_into_columns(final_rows)

# ---------- B) A–E тэмдэглэгээ, асуултын дугаар оноох ----------
def label_row_options(row):
    row = sorted(row, key=lambda b: b[0])   # x өсөхөөр
    letters = ['A','B','C','D','E']
    return list(zip(letters, row))

question_rows = {}   # q_num -> [('A',(x,y,w,h)), ...]
q = 1
for r in left_rows:
    question_rows[q] = label_row_options(r); q += 1
for r in right_rows:
    question_rows[q] = label_row_options(r); q += 1

assert len(question_rows) in (50, 49, 51), f"rows counted = {len(question_rows)}"

# ---------- C) Будсан эсэхийн оноо (bw-д цагаан хувь) ----------
# bw: THRESH_BINARY_INV тул "будсан" хэсэг ихэнхдээ 255 (цагаан)
def inner_fill_ratio(box, bw_img):
    x,y,w,h = box
    cx, cy = int(x + w/2), int(y + h/2)
    r = int(0.42*min(w,h))  # төвийн тойргийн радиус
    yy, xx = np.ogrid[-r:r+1, -r:r+1]
    mask = (xx*xx + yy*yy) <= r*r
    # ROI авч маск тавих
    y0, y1 = cy-r, cy+r+1
    x0, x1 = cx-r, cx+r+1
    if y0 < 0 or x0 < 0 or y1 > bw_img.shape[0] or x1 > bw_img.shape[1]:
        return 0.0
    roi = bw_img[y0:y1, x0:x1]
    white = (roi[mask] > 0).mean()  # 0..1
    return float(white)

# 250 хайрцгийн оноо
all_scores = []
per_box_score = {}  # (q,letter) -> score
for qnum, items in question_rows.items():
    for letter, (x,y,w,h) in items:
        s = inner_fill_ratio((x,y,w,h), bw)
        per_box_score[(qnum, letter)] = s
        all_scores.append(s)

all_scores = np.array(all_scores, dtype=np.float32)

# ---------- D) Босго тогтоох (Otsu эсвэл 2-кластер) ----------
# 0..255 болгож Otsu
scores_u8 = np.clip((all_scores*255).astype(np.uint8), 0, 255)
thr, _ = cv2.threshold(scores_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
thr = thr / 255.0
# хамгаалалтын хувиргагч
if not (0.10 <= thr <= 0.80):
    thr = 0.35

margin = 0.06               # маргаантай бүс
low_band, high_band = thr - margin, thr + margin

# ---------- E) Нэг мөрийн хариу гаргах ----------
answers = {}   # q -> {'selected': 'A'..'E' | 'blank' | 'multi' | 'ambiguous', 'scores': {...}}
for qnum, items in question_rows.items():
    row_scores = {letter: per_box_score[(qnum, letter)] for letter,_ in items}
    # хамгийн өндөр
    top_letter = max(row_scores, key=row_scores.get)
    top_score  = row_scores[top_letter]

    # хэд нь босго давсан бэ?
    above = [L for L,s in row_scores.items() if s >= thr]

    if len(above) == 0:
        sel = 'blank'
    elif len(above) > 1:
        # 2+ давсан бол multi, гэхдээ топ нь бусдаасаа илт хол байвал зөвшөөрч болно
        second = sorted(row_scores.values(), reverse=True)[1]
        if top_score - second >= 0.10:  # хангалттай зөрүү
            sel = top_letter
        else:
            sel = 'multi'
    else:
        # нэг л давсан ч маргаантай бүсэд байвал ambiguous
        sel = top_letter if top_score >= high_band else 'ambiguous' if top_score >= low_band else top_letter

    answers[qnum] = {'selected': sel, 'scores': row_scores}

# ---------- F) Визуалчлал (сонголтыг тэмдэглэх) ----------
viz = wrpimg.copy()
font = cv2.FONT_HERSHEY_SIMPLEX
for qnum, items in question_rows.items():
    for letter, (x,y,w,h) in items:
        s = per_box_score[(qnum, letter)]
        color = (0,255,0) if s >= thr else (0,128,255)  # ногоон=будсан, улбар=хоосон
        cv2.rectangle(viz, (x,y), (x+w, y+h), color, 2)
        cv2.putText(viz, f"{qnum}:{letter}", (x, y-3), font, 0.35, (0,0,255), 1, cv2.LINE_AA)


plt.figure(figsize=(10,14))
plt.title("Detected Answers")       
plt.imshow(cv2.cvtColor(viz, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.show()

# Хураангуй хэвлэх
ok = sum(1 for q,v in answers.items() if v['selected'] in list('ABCDE'))
blank = sum(1 for q,v in answers.items() if v['selected']=='blank')
multi = sum(1 for q,v in answers.items() if v['selected']=='multi')
amb  = sum(1 for q,v in answers.items() if v['selected']=='ambiguous')
print(f"[RESULT] chosen={ok}, blank={blank}, multi={multi}, ambiguous={amb}")
print("Saved: shablom_detected_labeled.png")
```

### Saving Answer

## Cell 14

```python
import json
from collections import OrderedDict

def answers_to_json(answers, thr, margin, out_path="answers1.json"):
    """
    answers:  {q: {'selected': 'A'..'E'|'blank'|'multi'|'ambiguous', 'scores': {'A':..,'B':..}}}
    thr:      float, otsu босго (0..1)
    margin:   float, маргаантай бүс (±margin)
    """
    # Асуултуудыг 1..N дарааллаар логоно
    ordered = OrderedDict(sorted(answers.items(), key=lambda kv: kv[0]))
    payload = {
        "meta": {
            "threshold": thr,
            "low_band": thr - margin,
            "high_band": thr + margin,
            "num_questions": len(ordered)
        },
        "questions": []
    }
    for q, row in ordered.items():
        # confidence: дээд 2 онооны зөрүү
        row_scores = row["scores"]
        top2 = sorted(row_scores.values(), reverse=True) + [0, 0]
        confidence = float(top2[0] - top2[1])
        payload["questions"].append({
            "q": int(q),
            "selected": row["selected"],
            "scores": {k: float(v) for k, v in row_scores.items()},
            "confidence": confidence
        })

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[JSON] Saved -> {out_path}")

# Дуудлага
answers_to_json(answers, thr, margin, out_path="answers1.json")
```

### Matching Answer

## Cell 16

```python
import json, csv
from collections import OrderedDict

def _load_answers(path):
    """
    path -> {"q":int, "selected":str, "scores":{A..E:float}} жагсаалт болгон нормчлоно.
    answers.json  (questions:[{q,selected,scores}])
    answers_with_boxes.json (questions:[{q,selected,options:[{letter,score,...}]}])
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    qlist = data.get("questions", [])
    out = OrderedDict()
    for item in qlist:
        q = int(item["q"])
        if "scores" in item:
            sel = str(item.get("selected", "") or "").upper()
            scores = {k.upper(): float(v) for k, v in item["scores"].items()}
        else:
            # options[]-оос сэргээе
            sel = str(item.get("selected", "") or "").upper()
            scores = {}
            for opt in item.get("options", []):
                L = str(opt.get("letter", "")).upper()
                scores[L] = float(opt.get("score", 0.0))
        out[q] = {"selected": sel, "scores": scores}
    return out

def _normalize_choice(x):
    x = (x or "").strip().upper()
    # зөвхөн A..E-г үлдээнэ; бусад (blank, multi, ambiguous...) → ""
    return x if x in ["A","B","C","D","E"] else ""

def compare_answer_json(key_path, student_path,
                        out_json="comparison.json",
                        out_csv="comparison.csv"):
    key = _load_answers(key_path)         # зөв хариулт
    stu = _load_answers(student_path)     # сурагч

    # Нийт асуултын индекс (нийлбэр)
    all_qs = sorted(set(key.keys()) | set(stu.keys()))

    rows = []
    summary = {"total": 0, "correct": 0, "wrong": 0,
               "blank": 0, "multi": 0, "ambiguous": 0, "missing_in_key": 0, "missing_in_student": 0}

    for q in all_qs:
        k_sel = _normalize_choice(key.get(q, {}).get("selected", ""))
        s_raw = (stu.get(q, {}) or {}).get("selected", "")
        s_sel = _normalize_choice(s_raw)

        status = ""
        if q not in key:
            status = "missing_in_key"; summary["missing_in_key"] += 1
        elif q not in stu:
            status = "missing_in_student"; summary["missing_in_student"] += 1
        else:
            # сурагчийн түүхий шошго (blank/multi/ambiguous) шалгая
            s_raw_norm = (s_raw or "").strip().lower()
            if s_sel == "":
                if s_raw_norm == "blank":
                    status = "blank"; summary["blank"] += 1
                elif s_raw_norm == "multi":
                    status = "multi"; summary["multi"] += 1
                elif s_raw_norm == "ambiguous":
                    status = "ambiguous"; summary["ambiguous"] += 1
                else:
                    # хоосон/тодорхойгүй гэж үзье
                    status = "blank"; summary["blank"] += 1
            else:
                if s_sel == k_sel:
                    status = "correct"; summary["correct"] += 1
                else:
                    status = "wrong"; summary["wrong"] += 1

        summary["total"] += 1
        rows.append({
            "q": q,
            "key": k_sel or "",
            "student": s_sel or s_raw,   # A..E биш бол түүхий шошгыг хадгална
            "status": status
        })

    # JSON тайлан
    report = {
        "summary": summary,
        "details": sorted(rows, key=lambda r: r["q"])
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[OK] JSON report -> {out_json}")

    # CSV тайлан
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["q", "key", "student", "status"])
        for r in sorted(rows, key=lambda r: r["q"]):
            w.writerow([r["q"], r["key"], r["student"], r["status"]])
    print(f"[OK] CSV report  -> {out_csv}")

    # Консолд товч хураангуй
    s = summary
    print(f'Total={s["total"]} | Correct={s["correct"]} | Wrong={s["wrong"]} | '
          f'Blank={s["blank"]} | Multi={s["multi"]} | Ambiguous={s["ambiguous"]}')

# Жишээ дуудах:
# compare_answer_json("answer.json", "answer1.json",
#                     out_json="comparison.json", out_csv="comparison.csv")
```

