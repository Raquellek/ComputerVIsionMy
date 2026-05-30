# 2025_Vision/lab10.ipynb

Source notebook: [`2025_Vision/lab10.ipynb`](../2025_Vision/lab10.ipynb)

## Cell 1

```python
import yt_dlp

url = "https://www.youtube.com/watch?v=2CIxM7x-Clc"
ydl_opts = {'outtmpl': 'lane.mp4'}  # output filename

with yt_dlp.YoutubeDL(ydl_opts) as ydl:
    ydl.download([url])
```

## Cell 2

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
def detect_lines(edges,frame):
    lines = cv2.HoughLinesP(edges,1,np.pi/180,40,minLineLength=60,maxLineGap=120)
    if lines is None: return None,None
    h,w = frame.shape[:2]; cx=w//2
    left,right=[],[]
    for l in lines:
        x1,y1,x2,y2=l[0]
        slope=(y2-y1)/(x2-x1+1e-6)
        length=np.hypot(x2-x1,y2-y1)
        if abs(slope)<0.3 or length<40: continue
        if slope<0 and x1<cx: left.append((slope,x1,y1,x2,y2))
        elif slope>0 and x1>cx: right.append((slope,x1,y1,x2,y2))
    def mean_line(data):
        if not data: return None
        data=np.array(data)
        slopes=data[:,0]
        mean_slope=np.median(slopes)
        data=data[(slopes>mean_slope-0.15)&(slopes<mean_slope+0.15)]
        x=np.hstack((data[:,1],data[:,3]))
        y=np.hstack((data[:,2],data[:,4]))
        if len(x)<4: return None
        p=np.polyfit(y,x,1)
        y1=h; y2=int(h*0.55)
        x1=int(np.polyval(p,y1)); x2=int(np.polyval(p,y2))
        return np.array([x1,y1,x2,y2])
    return mean_line(left),mean_line(right)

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

## Cell 3

```python
# speed_hud.py
import cv2
import numpy as np
from collections import deque, defaultdict

VIDEO_IN = "lane_1.mp4"

# --- Тохиргоо ---
STABILIZE = True          # Жижиг чичиргээг дарна
ENHANCE_CONTRAST = True   # Эсрэгцэл сайжруулна (CLAHE)
MIN_CONTOUR_AREA = 900    # Жижиг дуу чимээ шүүх
ID_MAX_DISAPPEAR = 25
SPEED_SMOOTH_WINDOW = 12  # Хурд тэгшлэх цонх (фрейм)
SELECT_MODE = "largest"   # "largest" (талбай хамгийн том обьект) эсвэл "center" (кадрын төвд хамгийн ойр)
HUD_POS = (20, 60)        # Хурдны текстийн байрлал (зүүн дээд)
FONT_SCALE = 1.6          # Том фонтоор гаргана
THICK = 3

# ---------- Туслах ----------
def enhance_frame(frame):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

def stabilize_frames(cap):
    ret, prev = cap.read()
    if not ret: return []
    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    frames = [prev]
    transforms = []

    while True:
        ret, frame = cap.read()
        if not ret: break
        frames.append(frame)
        cur_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        pts_prev = cv2.goodFeaturesToTrack(prev_gray, 200, 0.01, 30)
        if pts_prev is None:
            transforms.append((0,0,0))
            prev_gray = cur_gray
            continue
        pts_cur, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, cur_gray, pts_prev, None)
        good_prev = pts_prev[st.flatten()==1]
        good_cur  = pts_cur[st.flatten()==1]

        m, _ = cv2.estimateAffinePartial2D(good_prev, good_cur)
        if m is None:
            dx=dy=da=0
        else:
            dx = m[0,2]; dy = m[1,2]
            da = np.arctan2(m[1,0], m[0,0])
        transforms.append((dx,dy,da))
        prev_gray = cur_gray

    transforms = np.array(transforms) if len(transforms)>0 else np.zeros((0,3))
    def mav(a, k=21):
        if len(a)<3: return a
        k = min(k, len(a)-(len(a)%2==0))
        if k<3: k=3
        return np.convolve(a, np.ones(k)/k, mode='same')

    if len(transforms)>0:
        sm = np.copy(transforms)
        for i in range(3):
            sm[:,i] = mav(transforms[:,i], 21)
    else:
        sm = transforms

    stab = [frames[0]]
    h, w = frames[0].shape[:2]
    for i in range(1, len(frames)):
        dx, dy, da = sm[i-1]
        M = np.array([[np.cos(da), -np.sin(da), dx],
                      [np.sin(da),  np.cos(da), dy]], dtype=np.float32)
        stab.append(cv2.warpAffine(frames[i], M, (w,h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))
    return stab

class Calibrator:
    def __init__(self):
        self.points = []
        self.m_per_px = None
    def on_mouse(self, e,x,y,flags,param):
        if e==cv2.EVENT_LBUTTONDOWN:
            self.points.append((x,y))
            print("Clicked:", (x,y))
    def compute_scale(self, frame):
        clone = frame.copy()
        cv2.namedWindow("Calibration - click 2 pts, ENTER to confirm")
        cv2.setMouseCallback("Calibration - click 2 pts, ENTER to confirm", self.on_mouse)
        while True:
            tmp = clone.copy()
            for p in self.points:
                cv2.circle(tmp, p, 5, (0,255,0), -1)
            if len(self.points)==2:
                cv2.line(tmp, self.points[0], self.points[1], (0,255,255), 2)
            cv2.putText(tmp, "2 цэг дар, дараа нь ENTER", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40,200,255), 2)
            cv2.imshow("Calibration - click 2 pts, ENTER to confirm", tmp)
            k = cv2.waitKey(20) & 0xFF
            if k==13: break
            if k==27:
                cv2.destroyAllWindows(); return None
        cv2.destroyAllWindows()
        if len(self.points)!=2: return None
        p1,p2 = self.points
        px = np.linalg.norm(np.array(p1)-np.array(p2))
        real_m = float(input("Тэр хоёр цэгийн бодит зайг метрээр оруулна уу (ж: 3.7): ").strip())
        self.m_per_px = real_m / px
        print(f"[Calibration] {self.m_per_px:.6f} m/px")
        return self.m_per_px

# ---------- Гол ----------
def main():
    cap = cv2.VideoCapture(VIDEO_IN)
    if not cap.isOpened():
        print("Видео нээгдсэнгүй:", VIDEO_IN); return
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Фреймүүд
    if STABILIZE:
        print("Тогтворжуулж байна...")
        frames = stabilize_frames(cap)
        cap.release()
    else:
        frames=[]
        while True:
            ret,f = cap.read()
            if not ret: break
            frames.append(f)
        cap.release()
    if not frames:
        print("Frame алга"); return

    # Калибровк
    first = frames[len(frames)//10] if len(frames)>10 else frames[0]
    scale = Calibrator().compute_scale(first)
    if scale is None:
        print("Калибровк хийгдээгүй тул ойролцоо scale хэрэглэнэ (3.7м/кадрын өндөр).")
        scale = 3.7 / max(1,H)  # Зөв калибровк хийвэл илүү үнэн болно.

    # Гаралт
    out = cv2.VideoWriter('output_hud.mp4', cv2.VideoWriter_fourcc(*'mp4v'), fps, (W,H))

    backsub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=True)

    # Сонгосон "ганц" объектын centroid түүх
    hist = deque(maxlen=SPEED_SMOOTH_WINDOW)
    last_kmh = 0.0
    peak_kmh = 0.0
    mean_kmh_accum = 0.0
    mean_kmh_count = 0

    center_pt = np.array([W//2, H//2], dtype=float)

    for idx,frame in enumerate(frames, start=1):
        proc = enhance_frame(frame) if ENHANCE_CONTRAST else frame
        blur = cv2.GaussianBlur(proc, (5,5), 0)

        fg = backsub.apply(blur)
        fg = cv2.medianBlur(fg, 5)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k, iterations=2)
        fg = cv2.morphologyEx(fg, cv2.MORPH_DILATE, k, iterations=2)

        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # --- Нэг объект сонгох ---
        target_c = None
        target_rect = None
        best_score = -1e9

        for c in contours:
            area = cv2.contourArea(c)
            if area < MIN_CONTOUR_AREA: continue
            x,y,w,h = cv2.boundingRect(c)
            cx, cy = x + w/2, y + h/2

            if SELECT_MODE == "largest":
                score = area
            else:  # "center"
                d = np.linalg.norm(np.array([cx,cy]) - center_pt)
                score = -d  # төвд ойр байх тусмаа их оноо

            if score > best_score:
                best_score = score
                target_c = (int(cx), int(cy))
                target_rect = (x,y,w,h)

        # --- Хурд бодох (ганц centroid) ---
        if target_c is not None:
            hist.append((target_c[0], target_c[1], idx))
            if len(hist) >= 2:
                x1,y1,f1 = hist[0]
                x2,y2,f2 = hist[-1]
                px = np.linalg.norm(np.array([x2,y2]) - np.array([x1,y1]))
                meters = px * scale
                dt = (f2 - f1) / fps if f2>f1 else 1.0/fps
                mps = meters / max(dt, 1e-6)
                kmh = mps * 3.6
                # жоохон тэгшлэх
                last_kmh = 0.7*last_kmh + 0.3*kmh if last_kmh>0 else kmh
                peak_kmh = max(peak_kmh, last_kmh)
                mean_kmh_accum += last_kmh; mean_kmh_count += 1
        else:
            # объект түр алдагдвал хурдыг хадгалж, шинэчлэхгүй
            pass

        # --- Зөвхөн HUD гаргана (ямар ч хүрээ, контур зурахгүй) ---
        hud = frame.copy()

        # Доор background-н жаахан хар полосууд зурж уншигдах байдлыг сайжруулъя
        overlay = hud.copy()
        cv2.rectangle(overlay, (10, 10), (420, 110), (0,0,0), -1)
        cv2.addWeighted(overlay, 0.35, hud, 0.65, 0, hud)

        # Гол хурд (томоор)
        cv2.putText(hud, f"{last_kmh:5.1f} km/h", HUD_POS,
                    cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, (255,255,255), THICK, cv2.LINE_AA)
        # Жижиг тайлбар (optional)
        avg_kmh = (mean_kmh_accum/mean_kmh_count) if mean_kmh_count>0 else 0.0
        cv2.putText(hud, f"avg {avg_kmh:4.1f}   peak {peak_kmh:4.1f}",
                    (HUD_POS[0], HUD_POS[1]+32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2, cv2.LINE_AA)

        out.write(hud)
        cv2.imshow("Speed HUD (q quit)", hud)
        if (cv2.waitKey(1)&0xFF)==ord('q'):
            break

    out.release()
    cv2.destroyAllWindows()
    print("Дууслаа: output_hud.mp4 (зөвхөн хурдны HUD-тай)")
if __name__ == "__main__":
    main()
```

## Cell 4

```python
import yt_dlp

url = "https://www.youtube.com/watch?v=6q5_A5wOwDM"
ydl_opts = {'outtmpl': 'lane_1.mp4'}  # output filename

with yt_dlp.YoutubeDL(ydl_opts) as ydl:
    ydl.download([url])
```

## Cell 5

```python
import cv2
import numpy as np

cap = cv2.VideoCapture("lane_1.mp4")
lk_params = dict(winSize=(15, 15),
                 maxLevel=2,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
feature_params = dict(maxCorners=100, qualityLevel=0.3, minDistance=7, blockSize=7)

ret, old_frame = cap.read()
old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)
p0 = cv2.goodFeaturesToTrack(old_gray, **feature_params)

fps = cap.get(cv2.CAP_PROP_FPS)
pixel_per_meter = 25  # Таарах коэффициент (замын өргөн, стандарт consult)

while True:
    ret, frame = cap.read()
    if not ret: break
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    p1, st, err = cv2.calcOpticalFlowPyrLK(old_gray, frame_gray, p0, None, **lk_params)
    good_new = p1[st == 1]
    good_old = p0[st == 1]

    # Дундаж хөдөлгөөн (euclidean distance)
    speeds = np.linalg.norm(good_new - good_old, axis=1)
    avg_speed_pixels = np.mean(speeds)

    # Pixel → Meter, Frame → Second
    speed_m_s = avg_speed_pixels / pixel_per_meter * fps
    speed_kmh = speed_m_s * 3.6

    cv2.putText(frame, f"Speed: {speed_kmh:.1f} km/h", (30,60), cv2.FONT_HERSHEY_DUPLEX, 1.5, (0,255,255), 2)
    cv2.imshow('Speed HUD', frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

    old_gray = frame_gray.copy()
    p0 = good_new.reshape(-1,1,2)

cap.release()
cv2.destroyAllWindows()
```

