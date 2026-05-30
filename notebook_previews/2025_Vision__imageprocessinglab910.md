# 2025_Vision/imageprocessinglab910.ipynb

Source notebook: [`2025_Vision/imageprocessinglab910.ipynb`](../2025_Vision/imageprocessinglab910.ipynb)

# Lab 9,10 Hough line transformation

1. Example https://docs.opencv.org/3.4/d9/db0/tutorial_hough_lines.html

2. https://www.youtube.com/watch?v=2CIxM7x-Clc video speed lane detection

3. https://www.youtube.com/watch?v=6q5_A5wOwDM original video speed detection

4. https://www.youtube.com/watch?v=G2VaJvNNp4k result video (expected)

# Даалгавар 1
Hough transform ашиглан замын тусгаарлах зураасыг дүрс бичлэгээс илрүүлэх

# Даалгавар 2
Машины хурд тодорхойлох

Хугацаа 3 долоо хоног

# YouTube download video

# Usage pytube
 ```python
 >>> from pytube import YouTube
 >>> YouTube('https://youtu.be/2lAe1cqCOXo').streams.first().download()
 >>> yt = YouTube('http://youtube.com/watch?v=2lAe1cqCOXo')
 >>> yt.streams
  ... .filter(progressive=True, file_extension='mp4')
  ... .order_by('resolution')
  ... .desc()
  ... .first()
  ... .download()
  ```

## Cell 5

```python
import yt_dlp

url = "https://www.youtube.com/watch?v=2CIxM7x-Clc"
ydl_opts = {"outtmpl": "%(title)s.%(ext)s"}

with yt_dlp.YoutubeDL(ydl_opts) as ydl:
    ydl.download([url])
```

## Cell 6

```python
import cv2
import math
import numpy as np
```

## Cell 7

```python
import os
os.environ["QT_QPA_PLATFORM"] = "xcb"
```

## Cell 8

```python
import cv2
import numpy as np
import math

file = '/home/margd/Vision/Lane detect test data.mp4'
vid = cv2.VideoCapture(file)

if not vid.isOpened():
    print("❌ Видео файл нээгдсэнгүй")
    exit()

while True:
    ret, frame = vid.read()
    if not ret:
        print("Видео дууслаа.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 200, None, 3)

    cdst = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    cdstP = np.copy(cdst)

    # --- Standard Hough ---
    lines = cv2.HoughLines(edges, 1, np.pi / 180, 150, None, 0, 0)
    if lines is not None:
        for rho, theta in lines[:, 0]:
            a = math.cos(theta)
            b = math.sin(theta)
            x0 = a * rho
            y0 = b * rho
            pt1 = (int(x0 + 1000*(-b)), int(y0 + 1000*(a)))
            pt2 = (int(x0 - 1000*(-b)), int(y0 - 1000*(a)))
            cv2.line(cdst, pt1, pt2, (0,0,255), 2, cv2.LINE_AA)

    # --- Probabilistic Hough ---
    linesP = cv2.HoughLinesP(edges, 1, np.pi / 180, 50, None, 50, 10)
    if linesP is not None:
        for l in linesP[:, 0]:
            cv2.line(cdstP, (l[0], l[1]), (l[2], l[3]), (0,0,255), 2, cv2.LINE_AA)

    # Show frames
    cv2.imshow('Original Frame', frame)
    cv2.imshow('Probabilistic Hough Lines', cdstP)

    # Wait for 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
vid.release()
cv2.destroyAllWindows()
```

## Cell 9

```python
import cv2 
import numpy as np

prev_left_fit_average = prev_right_fit_average = None

def canny(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    canny = cv2.Canny(blur, 50, 150)
    return canny

def region_of_interest(image):
    height = image.shape[0]
    width = image.shape[1]
    polygons = np.array([[
        (int(width * 0.15), height),
        (int(width * 0.85), height),
        (int(width * 0.55), int(height * 0.6)),
        (int(width * 0.45), int(height * 0.6))
    ]])
    mask = np.zeros_like(image)
    cv2.fillPoly(mask, polygons, 255)
    masked_image = cv2.bitwise_and(image, mask)
    return masked_image

def make_coordinates(image, line_parameters):
    slope, intercept = line_parameters
    y1 = image.shape[0]
    y2 = int(y1 * (3 / 5))
    if slope == 0:
        slope = 0.1  # тэг болсон үед заавал бага тоо өгөөрэй.
    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)
    return np.array([x1, y1, x2, y2])

def average_slope_intercept(image, lines):
    left_fit = []
    right_fit = []
    for line in lines:
        x1, y1, x2, y2 = line.reshape(4)
        # calculate slope and intercept
        if x2 - x1 == 0:
            continue  # avoid division by zero
        slope = (y2 - y1) / (x2 - x1)
        intercept = y1 - slope * x1
        # filter out lines based on their slope
        if slope < -0.3 and slope > -0.9:  # left lane
            left_fit.append((slope, intercept))
        elif slope > 0.3 and slope < 0.9:  # right lane
            right_fit.append((slope, intercept))
    left_fit_average = np.average(left_fit, axis=0) if left_fit else None
    right_fit_average = np.average(right_fit, axis=0) if right_fit else None
    lines = []
    if left_fit_average is not None:
        lines.append(make_coordinates(image, left_fit_average))
    if right_fit_average is not None:
        lines.append(make_coordinates(image, right_fit_average))
    return np.array(lines)

def display_lines(image, lines):
    line_image = np.zeros_like(image)
    if lines is not None:
        for x1, y1, x2, y2 in lines:
            cv2.line(line_image, (x1, y1), (x2, y2), (255, 0, 0), 12)
    return line_image

cap = cv2.VideoCapture("Lane detect test data.mp4")
while(cap.isOpened()):
    _, frame = cap.read()
    canny_image = canny(frame)
    cropped_canny = region_of_interest(canny_image)
    lines = cv2.HoughLinesP(cropped_canny,2,np.pi/180, 100, np.array([]), minLineLength=40, maxLineGap=5
)
    averaged_lines = average_slope_intercept(frame, lines)
    line_image = display_lines(frame, averaged_lines)
    combo_image = cv2.addWeighted(frame, 0.9, line_image, 1, 1)
    cv2.imshow("result", combo_image)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

