# 2025_Vision/lab910.ipynb

Source notebook: [`2025_Vision/lab910.ipynb`](../2025_Vision/lab910.ipynb)

## Cell 1

```python
import cv2, numpy as np
from collections import deque

cap = cv2.VideoCapture("lane.mp4")

left_hist, right_hist = deque(maxlen=12), deque(maxlen=12)
prev_left, prev_right = None, None

# -------- Enhancement --------
def preprocess(frame):
    frame = cv2.resize(frame, (960,540))
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l,a,b = cv2.split(lab)
    clahe = cv2.createCLAHE(3.0,(8,8))
    l = clahe.apply(l)
    frame = cv2.cvtColor(cv2.merge((l,a,b)), cv2.COLOR_LAB2BGR)

    gamma = 1.1
    lut = np.array([((i/255.0)**(1/gamma))*255 for i in range(256)],dtype='uint8')
    frame = cv2.LUT(frame,lut)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_y = np.array([8,50,60]); upper_y = np.array([50,255,255])
    lower_w = np.array([0,0,200]); upper_w = np.array([255,50,255])
    mask_y = cv2.inRange(hsv,lower_y,upper_y)
    mask_w = cv2.inRange(hsv,lower_w,upper_w)
    mask = cv2.bitwise_or(mask_y,mask_w)
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    gray = cv2.cvtColor(cv2.bitwise_and(frame,frame,mask=mask),cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray,(5,5),0)
    edges = cv2.Canny(blur,50,150)
    return edges, frame

# -------- ROI --------
def roi(edges):
    h,w = edges.shape
    mask = np.zeros_like(edges)
    poly = np.array([[
        (80,h),(w//2-220,int(h*0.5)),(w//2+220,int(h*0.5)),(w-80,h)
    ]],np.int32)
    cv2.fillPoly(mask,poly,255)
    return cv2.bitwise_and(edges,mask)

# -------- Hough + filtering --------
def detect_lines(edges, frame):
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 40,
                            minLineLength=50, maxLineGap=120)
    if lines is None:
        return None, None

    h, w = frame.shape[:2]

    # ROI төв → жинхэнэ замын төвтэй илүү нийцнэ
    cx = w//2 - 40   # <- бага зэрэг зүүн тийш shift

    left, right = [], []

    for l in lines:
        x1, y1, x2, y2 = l[0]
        slope = (y2 - y1) / (x2 - x1 + 1e-6)

        length = np.hypot(x2 - x1, y2 - y1)

        # ---- FILTERS ----
        if abs(slope) < 0.25: 
            continue
        if length < 55:
            continue
        if y1 < h * 0.45 or y2 < h * 0.45: 
            continue  # дээш талын шум байхгүй болгоно

        # ---- LEFT / RIGHT ангилал ----
        x_mid = (x1 + x2) / 2

        if slope < 0 and x_mid < cx:
            left.append((slope, x1, y1, x2, y2))
        elif slope > 0 and x_mid > cx:
            right.append((slope, x1, y1, x2, y2))

    def make_line(data):
        if not data:
            return None

        data = np.array(data)
        slopes = data[:, 0]
        median_slope = np.median(slopes)

        # slope window илүү өргөн болгосон
        data = data[(slopes > median_slope - 0.18) &
                    (slopes < median_slope + 0.18)]

        if len(data) < 3:
            return None

        xs = np.hstack((data[:,1], data[:,3]))
        ys = np.hstack((data[:,2], data[:,4]))

        try:
            p = np.polyfit(ys, xs, 1)
        except:
            return None

        y1 = h
        y2 = int(h * 0.55)

        x1 = int(p[0] * y1 + p[1])
        x2 = int(p[0] * y2 + p[1])

        # хэт extreme бол reject
        if abs(x1 - x2) < 20:
            return None

        return np.array([x1, y1, x2, y2])

    return make_line(left), make_line(right)


# -------- Averaging --------
def smooth_line(cur, hist, prev):
    if cur is None: cur = prev
    if cur is not None: hist.append(cur)
    if len(hist)==0: return None
    return np.mean(hist,axis=0)

# -------- Draw --------
def draw(frame,left,right):
    line_img=np.zeros_like(frame)
    if left is not None:
        l=left.astype(int)
        cv2.line(line_img,(l[0],l[1]),(l[2],l[3]),(0,255,0),6)
    if right is not None:
        r=right.astype(int)
        cv2.line(line_img,(r[0],r[1]),(r[2],r[3]),(0,255,0),6)
    return cv2.addWeighted(frame,0.8,line_img,1,1)

# -------- Main --------
while cap.isOpened():
    ret,frame=cap.read()
    if not ret: break
    edges,base=preprocess(frame)
    cropped=roi(edges)
    left,right=detect_lines(cropped,base)

    left = smooth_line(left,left_hist,prev_left)
    right = smooth_line(right,right_hist,prev_right)
    prev_left,prev_right = left,right

    out = draw(base,left,right)
    cv2.imshow("Hough Stable v5 (Ultra Smooth)", out)
    if cv2.waitKey(10)==27: break

cap.release()
cv2.destroyAllWindows()
```

## Cell 2

```python
import cv2
import numpy as np

cap = cv2.VideoCapture("lane_1.mp4")

# FPS → бодит хугацааны delay
fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 0:
    fps = 30.0
delay = int(1000 / fps)

# 2 тасархай шугамын хоорондын бодит зай (м)
# Замын стандартаасаа хамаараад 10–15 м байдаг, өөрийн утгыг тавиарай
DASH_DISTANCE_M = 12.0

frame_idx = 0
last_pass_frame = None
prev_over_line = False
current_speed_kmh = 0.0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_idx += 1
    h, w = frame.shape[:2]

    # ---------------- 1) Цагаан хэсгийг гаргах (HLS) ----------------
    hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
    _, L, _ = cv2.split(hls)

    # тод цайвар хэсгийг binary болгоно
    _, binary = cv2.threshold(L, 200, 255, cv2.THRESH_BINARY)

    # ---------------- 2) ROI – замын голын трапец ----------------
    roi_mask = np.zeros_like(binary)

    pts = np.array([
        [int(0.35 * w), int(0.55 * h)],   # зүүн дээд
        [int(0.70 * w), int(0.55 * h)],   # баруун дээд
        [int(0.80 * w), h],               # баруун доод
        [int(0.25 * w), h]                # зүүн доод
    ], np.int32)

    cv2.fillPoly(roi_mask, [pts], 255)
    roi = cv2.bitwise_and(binary, roi_mask)

    # Жаахан цэвэрлэх, жижиг цоорхойг бөглөх
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    roi_clean = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, kernel, iterations=1)

    # ---------------- 3) Contour-оор тасархай сегментүүдийг олох ----------------
    contours, _ = cv2.findContours(
        roi_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    best_center = None
    best_cy = -1  # хамгийн доор байгааг сонгох

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 20:       # маш жижиг дуу чимээг алгас
            continue

        x, y, ww, hh = cv2.boundingRect(cnt)
        cx = x + ww / 2.0
        cy = y + hh / 2.0

        # --- Голын тасархай шугамыг сонгох FILTER-үүд ---

        # 1) Зурагны ХООРОНДЫН band (баруун хашлага, зүүн ирмэгийг хасна)
        if not (0.35 * w < cx < 0.55 * w):
            continue

        # 2) Замаас жаахан доод талд – тэнгэр, модноос хамгаална
        if cy < 0.50 * h:
            continue

        # 3) Тасархай хэсгийн чиглэлийг авна (зүгийг л ашиглаж байгаа)
        vx, vy, x0, y0 = cv2.fitLine(cnt, cv2.DIST_L2, 0, 0.01, 0.01)

        # centroid орчимд богино улаан шугам зурна (visualisation)
        length = 30
        pt1 = (int(cx - vx * length), int(cy - vy * length))
        pt2 = (int(cx + vx * length), int(cy + vy * length))
        cv2.line(frame, pt1, pt2, (0, 0, 255), 4)

        # хурд тооцоход ашиглахын тулд хамгийн доод сегментийг сонгоно
        if cy > best_cy:
            best_cy = cy
            best_center = (cx, cy)

    # ---------------- 4) Хурд тооцох ----------------
    # энэ шугамыг тасархай сегмент дээшээс доош гатлах бүрт 1 удаа тоолно
    pass_line_y = int(0.80 * h)
    cv2.line(frame, (0, pass_line_y), (w, pass_line_y), (255, 0, 0), 2)

    if best_center is not None:
        cx, cy = best_center
        # сонгосон (хамгийн доод) тасархай дээр ногоон цэг тавина
        cv2.circle(frame, (int(cx), int(cy)), 6, (0, 255, 0), -1)

        over_line = cy > pass_line_y

        # өмнө нь шугамын дээгүүр байгаагүй, энэ frame-д давсан бол → 1 тасархай өнгөрөв
        if over_line and not prev_over_line:
            if last_pass_frame is not None:
                dt = (frame_idx - last_pass_frame) / fps  # секунд
                if dt > 0:
                    v_m_s = DASH_DISTANCE_M / dt
                    v_kmh = v_m_s * 3.6

                    # бага зэрэг зөөлрүүлж дундажлах
                    alpha = 0.3
                    current_speed_kmh = alpha * v_kmh + (1 - alpha) * current_speed_kmh

            last_pass_frame = frame_idx

        prev_over_line = over_line
    else:
        prev_over_line = False  # сегмент олдоогүй бол дараагийн crossing-д бэлэн болгоно

    # ---------------- 5) Хурдыг дэлгэц дээр бичих ----------------
    cv2.putText(
        frame,
        f"{current_speed_kmh:.1f} km/h",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    cv2.imshow("center dashed lane + speed", frame)

    if cv2.waitKey(delay) & 0xFF == 27:   # ESC
        break

cap.release()
cv2.destroyAllWindows()
```

