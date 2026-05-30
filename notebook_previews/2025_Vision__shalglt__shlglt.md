# 2025_Vision/shalglt/shlglt.ipynb

Source notebook: [`2025_Vision/shalglt/shlglt.ipynb`](../2025_Vision/shalglt/shlglt.ipynb)

## Cell 1

```python
#527
```

## Cell 3

```python
#5
import cv2
import numpy as np

height, width = 480, 640

image = np.ones((height, width, 3), dtype=np.uint8)* 255

top_left = (100, 100)
bottom_right = (500, 300)
cv2.rectangle(image, top_left, bottom_right, (0, 0, 255), thickness=3)

cv2.imshow("Rectangle", image)
cv2.waitKey(0)
cv2.destroyAllWindows()

cv2.imwrite("rectangle_image.png", image)
```

## Cell 4

```python
#2
import matplotlib.pyplot as plt
img = cv2.imread("image.png")

gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

equalized_img = cv2.equalizeHist(gray_img)

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.title("Original Grayscale Image")
plt.imshow(gray_img, cmap='gray')
plt.axis('off') 
plt.subplot(1, 2, 2)
plt.title("Equalized Image")        
plt.imshow(equalized_img, cmap='gray')
plt.axis('off')
plt.show()
```

## Cell 5

```python
#7
img = cv2.imread("image copy.png")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

color= cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

corners = cv2.goodFeaturesToTrack(gray, maxCorners=100, qualityLevel=0.01, minDistance=10)
corners = np.int32(corners)

count = corners.shape[0]
for i in corners:
    x, y = i.ravel()
    cv2.circle(color, (x, y), 3, (0, 255, 0), -1)

cv2.imshow("Corners", color)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

