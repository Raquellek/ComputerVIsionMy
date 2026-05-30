# 2026_computer_vision/FCS322Laboratory34/lab3.ipynb

Source notebook: [`2026_computer_vision/FCS322Laboratory34/lab3.ipynb`](../2026_computer_vision/FCS322Laboratory34/lab3.ipynb)

## Cell 1

```python
import cv2
import numpy as np
from matplotlib import pyplot as plt
img = cv2.imread('img1.png')
kernel = np.ones((5,5),np.float32)/25
dst = cv2.filter2D(img,-1,kernel)
plt.subplot(121),plt.imshow(img),plt.title('Original')
plt.xticks([]), plt.yticks([])
plt.subplot(122),plt.imshow(dst),plt.title('Averaging')
plt.xticks([]), plt.yticks([])
plt.show()
```

## Cell 2

```python
import cv2
import numpy as np
from matplotlib import pyplot as plt
img = cv2.imread('img1.png')
blur = cv2.blur(img,(5,5))
plt.subplot(121),plt.imshow(img),plt.title('Original')
plt.xticks([]), plt.yticks([])
plt.subplot(122),plt.imshow(blur),plt.title('Blurred')
plt.xticks([]), plt.yticks([])
plt.show()
```

## Cell 3

```python
mean, std_dev = 0, 25
gaussian_noise = np.random.normal(mean, std_dev, img.shape).astype(np.float32)
dst = cv2.add(img.astype(np.float32), gaussian_noise)

dst = np.clip(dst, 0, 255).astype(np.uint8)

blurdst = cv2.blur(dst,(5,5))

plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1), plt.imshow(img), plt.title('Original')
plt.xticks([]), plt.yticks([])
plt.subplot(1, 3, 2), plt.imshow(dst), plt.title('Gaussian Noise')
plt.xticks([]), plt.yticks([])
plt.subplot(1, 3, 3), plt.imshow(blurdst), plt.title('Blurred Gaussian Noise')
plt.xticks([]), plt.yticks([])
plt.show()
```

## Cell 4

```python

def add_salt_and_pepper_noise(image, prob=0.02):
    noisy_image = image.copy()
    num_salt = int(prob * image.size * 0.5)
    num_pepper = int(prob * image.size * 0.5)

    coords = [np.random.randint(0, i - 1, num_salt) for i in image.shape[:2]]
    noisy_image[coords[0], coords[1]] = [255, 255, 255]

    coords = [np.random.randint(0, i - 1, num_pepper) for i in image.shape[:2]]
    noisy_image[coords[0], coords[1]] = [0, 0, 0]

    return noisy_image

dst_salt_pepper = add_salt_and_pepper_noise(img)


plt.figure(figsize=(12, 6))
plt.subplot(121), plt.imshow(img), plt.title("Original Image")
plt.axis('off')
plt.subplot(122), plt.imshow(dst_salt_pepper), plt.title("Salt-and-Pepper Noise")
plt.axis('off')
plt.show()
```

