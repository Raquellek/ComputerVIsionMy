# 2026_computer_vision/Lab 5-6-moodle/lab_5,6.ipynb

Source notebook: [`2026_computer_vision/Lab 5-6-moodle/lab_5,6.ipynb`](../2026_computer_vision/Lab 5-6-moodle/lab_5,6.ipynb)

# F.CS322 Computer Vision Laboratory 5,6

## Cell 2

```python

import numpy as np
from numpy.fft import fft2, ifft2, fftshift, ifftshift
from numpy import angle, real
from numpy import exp, abs, pi, sqrt
import matplotlib.pyplot as plt
import cv2 as cv
import scipy.ndimage as ndimage

def imshow(im, cmap='gray'):

    im = np.clip(im, 0, 1)
    plt.imshow(im, cmap=cmap)
```

## Асуудал 1

## Cell 4

```python
A = cv.imread('apple.png')
B = cv.imread('orange.png')

A = cv.resize(A, (256, 256))
B = cv.resize(B, (256, 256))

G = A.copy()
gpA = [G]
for i in range(6):
    G = cv.pyrDown(G)
    print(G.shape)
    gpA.append(G)


G = B.copy()
gpB = [G]
for i in range(6):
    G = cv.pyrDown(G)
    print(G.shape)
    gpB.append(G)

lpA = [gpA[5]]
for i in range(5,0,-1):
    GE=cv.pyrUp(gpA[i])
    L = cv.subtract(gpA[i-1], GE)
    print(L.shape)
    lpA.append(L)

lpB = [gpB[5]]
for i in range(5, 0 ,-1):
    GE=cv.pyrUp(gpB[i])
    L = cv.subtract(gpB[i-1],GE)
    lpB.append(L)

LS = []
for la, lb in zip(lpA, lpB):
    rows, cols, dpt = la.shape
    ls = np.hstack((la[:, 0:cols//2], lb[:,cols//2:]))
    LS.append(ls)

ls_ = LS[0]
for i in range(1,6):
    ls_ = cv.pyrUp(ls_)
    ls_ = cv.add(ls_, LS[i])

real = np.hstack((A[:,:cols//2],B[:,cols//2:]))

cv.imwrite("hybrid.png", ls_)
```

## Асуудал 2

## Cell 6

```python
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

def intensityscale(raw_img):
    v_min, v_max = raw_img.min(), raw_img.max()

    if v_max - v_min < 1e-8:
        return np.clip(raw_img, 0, 1)

    scaled_im = (raw_img - v_min) / (v_max - v_min)
    meangray = np.mean(scaled_im)
    scaled_im = scaled_im - meangray + 0.5
    scaled_im = np.clip(scaled_im, 0, 1)

    return scaled_im

# Hybrid image унших
A = cv.imread("einsteinandwho.jpg")
A = cv.cvtColor(A, cv.COLOR_BGR2RGB)
A = A.astype(np.float32) / 255.0

# Low frequency-г илүү хүчтэй blur-аар авах
low = cv.GaussianBlur(A, (61, 61), 20)

# High frequency
high = A - low

# Харагдах байдлыг сайжруулах
low_vis = (low - low.min()) / (low.max() - low.min() + 1e-8)
high_vis = intensityscale(high)

# Plot
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(A)
plt.title("Hybrid Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(low_vis)
plt.title("Recovered Low Frequency")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(high_vis)
plt.title("Recovered High Frequency")
plt.axis("off")

plt.tight_layout()
plt.show()

# Save
cv.imwrite("recovered_low.png", (low_vis * 255).astype(np.uint8)[:, :, ::-1])
cv.imwrite("recovered_high.png", (high_vis * 255).astype(np.uint8)[:, :, ::-1])
```

## Cell 7

```python
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

def intensityscale(raw_img):
    v_min, v_max = raw_img.min(), raw_img.max()
    if v_max - v_min < 1e-8:
        return np.clip(raw_img, 0, 1)

    scaled = (raw_img - v_min) / (v_max - v_min)
    scaled = scaled - np.mean(scaled) + 0.5
    return np.clip(scaled, 0, 1)

# -----------------------------
# Зураг унших
# -----------------------------
img = cv.imread("einsteinandwho.jpg")
img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
img = cv.resize(img, (256, 256))
img = img.astype(np.float32) / 255.0

# -----------------------------
# 1. Gaussian pyramid
# -----------------------------
levels = 5
gp = [img]
G = img.copy()

for i in range(levels):
    G = cv.pyrDown(G)
    gp.append(G)

print("Gaussian pyramid:")
for i, g in enumerate(gp):
    print(i, g.shape)

# -----------------------------
# 2. Laplacian pyramid
# -----------------------------
lp = []
for i in range(len(gp) - 1):
    up = cv.pyrUp(gp[i + 1], dstsize=(gp[i].shape[1], gp[i].shape[0]))
    lap = gp[i] - up
    lp.append(lap)

# -----------------------------
# 3. Low-frequency авах level сонгох
# -----------------------------
low_level = 3   # 2, 3, 4 гэж туршиж үз
low = gp[low_level].copy()

# original size хүртэл өсгөнө
while low.shape[:2] != img.shape[:2]:
    low = cv.pyrUp(low)
    if low.shape[0] > img.shape[0] or low.shape[1] > img.shape[1]:
        low = cv.resize(low, (img.shape[1], img.shape[0]))

low = cv.resize(low, (img.shape[1], img.shape[0]))
low_vis = np.clip(low, 0, 1)

# -----------------------------
# 4. High-frequency
# -----------------------------
high = img - low_vis
high_vis = intensityscale(high)

# -----------------------------
# 5. Reconstruction
# -----------------------------
reconstructed = np.clip(low_vis + high, 0, 1)

# -----------------------------
# Харагдуулах
# -----------------------------
plt.figure(figsize=(14, 8))

plt.subplot(2, 3, 1)
plt.imshow(img)
plt.title("Original")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.imshow(low_vis)
plt.title(f"Low Frequency (gp[{low_level}])")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(high_vis)
plt.title("High Frequency")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.imshow(reconstructed)
plt.title("Reconstructed")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.imshow(np.clip(gp[low_level], 0, 1))
plt.title(f"Gaussian Level {low_level}")
plt.axis("off")

plt.subplot(2, 3, 6)
plt.imshow(intensityscale(lp[0]))
plt.title("First Laplacian")
plt.axis("off")

plt.tight_layout()
plt.show()
```

## Cell 8

```python
# scale хийсэн зургийн утга нь [0,1] хүртэл байна. Илүү сайн харагдуулахын тулд 0.5 гэсэн дундаж утгатай байна.

def intensityscale(raw_img):

    #  [мин, max] -аас [0, 1] хүртэл утгатай дүрсний хэмжээг томсгоно.
    v_min, v_max = raw_img.min(), raw_img.max()
    scaled_im = (raw_img * 1.0 - v_min) / (v_max - v_min)

    # дундаж утга 0.5.
    meangray = np.mean(scaled_im)
    scaled_im = scaled_im - meangray + 0.5

    #  [0, 1]
    scaled_im = np.clip(scaled_im, 0, 1)

    return scaled_im


A = cv.imread("einsteinandwho.jpg")

### Кодыг гүйцээж доор бичнэ үү
```

## Асуудал 3.a

## Cell 10

```python
# 9x9 зураг
imSize = 9

# бид im1 болон im2-ын өөрчлөлтийг 4x-ээр томруулан

magnificationFactor = 4

#  хөдөлгөөн (0, 0) (0, 1)
im1 = np.zeros([imSize, imSize])
im2 = np.zeros([imSize, imSize])
im1[0,0] = 1
im2[0,1] = 1

ff1 = fftshift(fft2(im1))
ff2 = fftshift(fft2(im2))

plt.figure()
plt.subplot(121)
imshow(im1)
plt.subplot(122)
imshow(im2)

plt.figure()
plt.subplot(121)
imshow(angle(ff1))
plt.subplot(122)
imshow(angle(ff2))
```

### Magnify Change

## Cell 12

```python
def magnifyChange(im1, im2, magnificationFactor):

    # phase-ийн шилжилтийн давтамжийг тодорхойлно
    im1Dft = fft2(im1)
    im2Dft = fft2(im2)
    phaseShift = im2Dft * np.conj(im1Dft)
    phaseShift /= np.abs(phaseShift) + 1e-8
    # phase-ийн давтамжийг өсгөх
    magnifiedDft =im1Dft * (phaseShift ** magnificationFactor)

    # томруулсан үе шат нь зургийн орон зайд ямар шалтгаантай байдаг вэ?

    magnified = ifft2(magnifiedDft).real

    return magnified
```

**HINT:** If you're not familiar with complex number in python, here's a quickstart.

## Cell 14

```python
# комплекс тоо үүсгэх
x = 1 + 1j
print("x =", x)
print("x.real", x.real, "x.imag", x.imag)

# magnitude болон phase комплекс тоо
mag = abs(x)
phase = angle(x)

print("Magnitude", mag)
print("Phase", phase)

# Euler's томъёо
y = mag * exp(phase * 1j)
print("y =", y)
```

## Cell 15

```python
# байрлалын өөрчлөлтийг томруулах
magnified = magnifyChange(im1, im2, magnificationFactor)

plt.figure(figsize=(12,36))
plt.subplot(131)
imshow(im1); plt.title('im1')

plt.subplot(132)
imshow(im2); plt.title('im2')

plt.subplot(133)
imshow(magnified); plt.title('magnified')
plt.savefig("problem_3a.png", bbox_inches="tight")
```

## Асуудал 3.b

## Cell 17

```python
import numpy as np
import matplotlib.pyplot as plt
from numpy.fft import fft2, ifft2

def magnifyChange(im1, im2, magnificationFactor):
    # Fourier transform
    im1Dft = fft2(im1)
    im2Dft = fft2(im2)

    # зөвхөн phase difference
    phaseDiff = np.angle(im2Dft * np.conj(im1Dft))

    # phase-ийг өсгөх
    magnifiedPhase = magnificationFactor * phaseDiff

    # magnitude-г im1-ээс авч, phase-г өөрчилж шинэ Fourier domain үүсгэнэ
    magnifiedDft = np.abs(im1Dft) * np.exp(1j * (np.angle(im1Dft) + magnifiedPhase))

    # image space руу буцаах
    magnified = np.real(ifft2(magnifiedDft))

    return magnified


# 9x9 зураг
imSize = 9

# бид im1 болон im2-ын өөрчлөлтийг 4x-ээр томруулна
magnificationFactor = 4

# хөндлөн хөдөлгөөн (0,0) -> (0,1)
# босоо хөдөлгөөн (8,8) -> (7,8)
im1 = np.zeros([imSize, imSize], dtype=np.float32)
im2 = np.zeros([imSize, imSize], dtype=np.float32)

im1[0,0] = 1
im2[0,1] = 1

im1[8,8] = 1
im2[7,8] = 1

# хүлээгдэж буй үр дүн
expected = np.zeros([imSize, imSize], dtype=np.float32)
expected[0,4] = 1   # (0,0) -> (0,4)
expected[4,8] = 1   # (8,8) -> (4,8)

# байрлалын өөрчлөлтийг томруулах
magnified = magnifyChange(im1, im2, magnificationFactor)

plt.figure(figsize=(12, 4))

plt.subplot(141)
plt.imshow(im1, cmap='gray')
plt.title('im1')
plt.axis('off')

plt.subplot(142)
plt.imshow(im2, cmap='gray')
plt.title('im2')
plt.axis('off')

plt.subplot(143)
plt.imshow(expected, cmap='gray')
plt.title('expected')
plt.axis('off')

plt.subplot(144)
plt.imshow(magnified, cmap='gray')
plt.title('magnified')
plt.axis('off')

plt.savefig("problem_3b.png", bbox_inches="tight")
plt.show()
```

## Асуудал 3.c

## Cell 19

```python
# 9x9 зураг
imSize = 9

# бид im1 болон im2-ын өөрчлөлтийг 4x-ээр томруулна
magnificationFactor = 4

# Гаусс цонхны өргөн

sigma = 2

# хөндлөн хөдөлгөөн (1, 1) (1, 2)
# нэмэлт хөндлөн хөдөлгөөн (9, 9) хүртэл (8, 9)
im1 = np.zeros([imSize, imSize])
im2 = np.zeros([imSize, imSize])
im1[0,0] = 1
im2[0,1] = 1
im1[8,8] = 1
im2[7,8] = 1

# зургийн цонхыг томруулж, үр дүнг нэгтгэнэ.
magnified = np.zeros([imSize, imSize])

# Гауссийн цонхыг тооцоолох мешгрид

X, Y = np.meshgrid(np.arange(imSize), np.arange(imSize))

for y in range(0, imSize, 2*sigma):
    for x in range(0, imSize, 2*sigma):
        gaussianMask = np.exp(-((X - x)**2 + (Y - y)**2) / (2 * sigma**2))
        windowMagnified = magnifyChange(im1* gaussianMask,
                                        im2*gaussianMask,
            magnificationFactor)
        magnified = magnified + windowMagnified
 
plt.figure(figsize=(12,36))
plt.subplot(131)
imshow(im1); plt.title('im1')

plt.subplot(132)
imshow(im2); plt.title('im2')

plt.subplot(133)
imshow(magnified); plt.title('magnified')
plt.savefig("problem_3c.png", bbox_inches="tight")
```

## Асуудал 3.d

## Cell 21

```python
import numpy as np
import cv2

cap = cv2.VideoCapture('bill.avi')

# видео жагсаалт

frames = []

while(cap.isOpened()):
    # видео бичлэгээс кадр унших

    ret, frame = cap.read()

    if ret is False:
        break

    frames.append(frame)

cap.release()

# масштаб 0-1 хүртэл

frames = np.array(frames) / 255.
print("frames size:", frames.shape, "# (nb_frames, height, width, channel)")

# өндөр, өргөн авах

numFrames = frames.shape[0]
height = frames.shape[1]
width = frames.shape[2]
```

### Motion magnification
**Энд** кодыг бөглөх

## Cell 23

```python
# Хөдөлгөөнийг 10x томруулах

magnificationFactor = 10

# Гауссын цонхны өргөн

sigma = 13

# хөдөлгөөний дундаж альфа

alpha = 0.5

# видеоны цонхыг томруулж, үр дүнг нэгтгэнэ.

magnified = np.zeros_like(frames)

# Гауссийн цонхыг тооцоолох мешгрид

X, Y = np.meshgrid(np.arange(width), np.arange(height))

# зурагнуудын цонхнууд дээрх давтаж

xRange = list(range(0, width, 2*sigma))
yRange = list(range(0, height, 2*sigma))
numWindows = len(xRange) * len(yRange)
windowIndex = 1

for y in yRange:
    for x in xRange:
        for channelIndex in range(3): # RGB сувгууд
            for frameIndex in range(numFrames):

                # зурганд цонх үүсгэх

                gaussianMask = np.exp(-((X - x)**2 + (Y - y)**2) / (2 * sigma**2))
                windowedFrames = gaussianMask * frames[frameIndex,:,:,channelIndex]

                # одоо байгаа цонх/сувагт шилжих дундаж үе шатыг эхлүүлэх

                if frameIndex == 0:
                    windowAveragePhase = angle(fft2(windowedFrames))

                windowDft = fft2(windowedFrames)

                # тооцооллын үе шат нь өнцөгт орон зайг боож байгаа цагаас хойш [-pi, pi] руу шилжих, хязгаарлах

                windowPhaseShift = angle(windowDft) - windowAveragePhase
                windowPhaseShift[windowPhaseShift > pi] = windowPhaseShift[windowPhaseShift > pi] - 2 * pi
                windowPhaseShift[windowPhaseShift < -pi] = windowPhaseShift[windowPhaseShift < -pi] + 2 * pi

                # фазын өөрчлөлтийг томруулах
                windowMagnifiedPhase =  windowAveragePhase + magnificationFactor * windowPhaseShift

                # зураганд буцаан хөрвүүлэх
                windowMagnifiedDft = np.abs(windowDft) * np.exp(1j * windowMagnifiedPhase)
                windowMagnified = abs(ifft2(windowMagnifiedDft))

                # дундаж шилжилтийг шинэчлэх

                windowPhaseUnwrapped = windowAveragePhase + windowPhaseShift
                windowAveragePhase = alpha * windowAveragePhase + (1 - alpha) * windowPhaseUnwrapped


                magnified[frameIndex,:,:,channelIndex] = magnified[frameIndex,:,:,channelIndex] + windowMagnified

        # print
        print('{}/{}'.format(windowIndex, numWindows), end='\r')
        windowIndex += 1
```

## Cell 24

```python
outputs = magnified / np.max(magnified)
for channelIndex in range(3):
    originalFrame = frames[0,:,:,channelIndex]
    magnifiedFrame = outputs[0,:,:,channelIndex]
    scale = np.std(originalFrame[:]) / np.std(magnifiedFrame[:])
    originalMean = np.mean(originalFrame[:])
    magnifiedMean = np.mean(magnifiedFrame[:])
    outputs[:,:,:,channelIndex] = magnifiedMean + scale * (outputs[:,:,:,channelIndex] - magnifiedMean)

outputs = np.clip(outputs, 0, 1)
```

## Cell 25

```python
# гаралтын видео үүсгэх

fourcc = cv2.VideoWriter_fourcc('M','J','P','G')
# fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter('bill_magnified.avi',fourcc, 30.0, (height, width))

for i in range(frames.shape[0]):
    # зургийг буцаан 0-255-д хөрвүүлэх
    frame = (np.clip(outputs[i], 0, 1) * 255).astype(np.uint8)

    # видео бичлэгийг бичих
    out.write(frame)

out.release()
```

# Асуудал 4: Eulerian Motion Magnification (ХО-4, КУС-4)

Эхлээд видеоны бүх фреймүүдийг уншъя.

## Cell 28

```python
import numpy as np
import cv2
import scipy.signal as signal
import scipy.fftpack as fftpack
import matplotlib.pyplot as plt


cap = cv2.VideoCapture('baby.mp4')
fps = int(cap.get(cv2.CAP_PROP_FPS))

# видео зургийн жагсаалт

frames = []

while(cap.isOpened()):
    # видео бичлэгээс кадр унших

    ret, frame = cap.read()

    if ret is False:
        break
    frame = cv2.resize(frame, (424, 240))
    frame = frame[:, 80:80+240]
    frames.append(frame)

cap.release()


frames = np.array(frames) / 255.
print("frames size:", frames.shape, "# (nb_frames, height, width, channel)")


numFrames = frames.shape[0]
height = frames.shape[1]
width = frames.shape[2]

# Пирамидыг харуулах/дүрслэх функц

def display_pyramid(pyramid):
  N = len(pyramid)
  for lvl in range(len(pyramid)):
    plt.subplot(1, N, lvl+1)
    imshow(intensityscale(pyramid[lvl][0, ..., ::-1]))
```

# Асуудал 4a: Gaussian pyramid

Бид эхлээд оролтын хүрээний гауссиан пирамид үүсгэх функцийг бичнэ. Энэ функц нь олон тооны N фрейм (N, H, W, 3) авч, хамгийн сайнаас эхлэн гауссийн пирамидтай дүйцэхүйц оролт бүрд нь кадруудын жагсаалтыг гаргадаг.


## Cell 30

```python
def create_gaussian_pyramid(vid, num_levels=4):
    pyramid = [vid]

    current_level = vid
    for _ in range(num_levels - 1):
        downsampled = []
        for frame in current_level:
            down = cv2.pyrDown(frame)
            downsampled.append(down)
        current_level = np.array(downsampled)
        pyramid.append(current_level)

    return pyramid
```

## Cell 31

```python
gaussian_pyramid = create_gaussian_pyramid(frames)
```

## Cell 32

```python
display_pyramid(gaussian_pyramid)
plt.savefig("gaussian_pyramid.png", bbox_inches="tight")
```

# Асуудал 4b: Laplacian pyramid
Одоо 4а-д гаргасан гауссиан пирамидыг ашиглан Laplacian пирамидыг хийцгээе.

## Cell 34

```python
def create_laplacian_pyramid(gaussian_pyramid):

    num_levels = len(gaussian_pyramid)
    laplacian_pyramid = []

    for i in range(num_levels - 1):

        current_level = gaussian_pyramid[i]
        next_level = gaussian_pyramid[i + 1]

        upsampled = []

        for frame in next_level:
            up = cv2.pyrUp(frame)
            upsampled.append(up)

        upsampled = np.array(upsampled)

        # Laplacian = Gaussian - expanded next Gaussian
        laplacian = current_level - upsampled
        laplacian_pyramid.append(laplacian)

    # хамгийн жижиг Gaussian түвшинг Laplacian pyramid-д нэмнэ
    laplacian_pyramid.append(gaussian_pyramid[-1])

    return laplacian_pyramid
```

## Cell 35

```python
laplacian_pyramid = create_laplacian_pyramid(gaussian_pyramid)
```

## Cell 36

```python
display_pyramid(laplacian_pyramid)
plt.savefig("laplacian_pyramid.png", bbox_inches="tight")
```

# Асуудал 4c: Butter bandpass шүүлтүүр

## Cell 38

```python
def butter_bandpass_filter(laplace_video, low_freq, high_freq, fs, filter_order=5):
    omega = 0.5 * fs
    low = low_freq / omega
    high = high_freq / omega

    # bandpass Butterworth filter
    b, a = signal.butter(filter_order, [low, high], btype='bandpass')

    # time axis буюу frame axis=0 дээр filter хийх
    y = signal.lfilter(b, a, laplace_video, axis=0)

    return y


amplification = 20
low = 0.4
high = 3.0

bandpass_filtered = []
for i in range(len(laplacian_pyramid)):
    # laplacian pyramid-ийн түвшин бүр дээр temporal bandpass filter хэрэгжүүлэх
    filtered = butter_bandpass_filter(laplacian_pyramid[i], low, high, fps)
    filtered *= amplification
    bandpass_filtered.append(filtered)
```

# Асуудал 4d: Өргөтгөсөн шүүлтүүртэй дохиог нэгтгэн томруулсан видеог авах

## Cell 40

```python
### Бүх bandpass filtered дохионуудыг нэгтгэх

reconstructed = bandpass_filtered[-1]

for i in range(len(bandpass_filtered) - 2, -1, -1):
    upsampled = []
    for frame in reconstructed:
        up = cv2.pyrUp(frame)
        upsampled.append(up)
    upsampled = np.array(upsampled)

    reconstructed = upsampled + bandpass_filtered[i]

# Эцсийн гаралт = анхны видео + томруулсан дохио
euler_magnified_video = frames + reconstructed

# Хүрээг зөв интервалд хавчих
euler_magnified_video = np.clip(euler_magnified_video, 0, 1)
```

## Cell 41

```python
### Тэмдэглэгээ:
### Үр дүнгийн видео бичлэг нь шуугиантай томруулсан видео үзүүлэхээсээ өмнө 4 секунд орчим алдаатай томруулан харуулах магадлалтай. Анхны эд зүйлсийг үл тоомсорлох хэрэгтэй

# гаралтын видео үүсгэх

fourcc = cv2.VideoWriter_fourcc('M','J','P','G')
# fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter('baby_euler_magnification.avi', fourcc, 30.0, (height, width))

for i in range(frames.shape[0]):
    # зургийг 0-255 буцаан хөрвүүлэх
    frame = (np.clip(euler_magnified_video[i], 0, 1) * 255).astype(np.uint8)

    # видео бичих
    out.write(frame)

out.release()
```

