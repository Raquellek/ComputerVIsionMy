# 2025_Vision/Lab 4,5,6.ipynb

Source notebook: [`2025_Vision/Lab 4,5,6.ipynb`](../2025_Vision/Lab 4,5,6.ipynb)

# Image Processing CookBook
## Chapter 02
### Author: Sandipan Dey

### Histogram Matching

## Cell 3

```python
%matplotlib inline
from skimage.exposure import cumulative_distribution
from skimage.io import imread
from skimage.color import rgb2gray
import matplotlib.pylab as plt
import numpy as np

def hist_matching(c, c_t, im):
    b = np.interp(c, c_t, np.arange(256))   # find closest matches to b_t
    pix_repl = {i:b[i] for i in range(256)} # dictionary to replace the pixels
    mp = np.arange(0,256)
    for (k, v) in pix_repl.items():
        mp[k] = v
    s = im.shape
    im = np.reshape(mp[im.ravel()], im.shape)
    im = np.reshape(im, s)
    return im

def cdf(im):
    c, b = cumulative_distribution(im)
    #print(b)
    for i in range(b[0]):
        c = np.insert(c, 0, 0)
    for i in range(b[-1]+1, 256):
        c = np.append(c, 1)
    return c

im = imread('images/goddess.png').astype(np.uint8)
im_t = imread('images/leaves.png')
print(np.max(im), np.max(im_t))

im1 = np.zeros(im.shape).astype(np.uint8)
for i in range(3):
    c = cdf(im[...,i])
    c_t = cdf(im_t[...,i])
    im1[...,i] = hist_matching(c, c_t, im[...,i])

plt.figure(figsize=(20,17))
plt.subplots_adjust(left=0, top=0.95, right=1, bottom=0, wspace=0.05, hspace=0.05)
plt.subplot(221), plt.imshow(im), plt.axis('off'), plt.title('Input Image', size=25)
plt.subplot(222), plt.imshow(im_t), plt.axis('off'), plt.title('Template Image', size=25)
plt.subplot(223), plt.imshow(im1[...,:3]), plt.axis('off'), plt.title('Output Image', size=25)
plt.show()
```

## Cell 4

```python
im = imread('images/rocks.png').astype(np.uint8)
im_t = imread('images/sun.png')
print(np.max(im), np.max(im_t))

im1 = np.zeros(im.shape).astype(np.uint8)
for i in range(3):
    c = cdf(im[...,i])
    c_t = cdf(im_t[...,i])
    im1[...,i] = hist_matching(c, c_t, im[...,i])

plt.figure(figsize=(20,15))
plt.subplots_adjust(left=0, top=0.95, right=1, bottom=0, wspace=0.05, hspace=0.05)
plt.subplot(221), plt.imshow(im), plt.axis('off'), plt.title('Input Image', size=25)
plt.subplot(222), plt.imshow(im_t), plt.axis('off'), plt.title('Template Image', size=25)
plt.subplot(223), plt.imshow(im1[...,:3]), plt.axis('off'), plt.title('Output Image', size=25)
plt.show()
```

### Edge Detection with Canny, LOG / Zero-Crossing and Wavelets

## Cell 6

```python
import matplotlib.pyplot as plt
import SimpleITK as sitk

image = sitk.ReadImage('images/cameraman.png',sitk.sitkInt8) # 8-bit cameraman grayscale image
image = sitk.Cast(image, sitk.sitkFloat64)

# Compute the Canny filter for two values of sigma
edges1 = sitk.CannyEdgeDetection(image, lowerThreshold=5, upperThreshold=10, variance=[1, 1])
edges2 = sitk.CannyEdgeDetection(image, lowerThreshold=5, upperThreshold=10, variance=[3, 3])

# Convert to numpy array for display
image = sitk.GetArrayFromImage(image)
edges1 = sitk.GetArrayFromImage(edges1)
edges2 = sitk.GetArrayFromImage(edges2)

# display results
fig = plt.figure(figsize=(20, 6))

plt.subplot(131), plt.imshow(image.astype(np.uint8), cmap=plt.cm.gray), plt.axis('off'), plt.title('Input image', fontsize=20)
plt.subplot(132), plt.imshow(edges1, cmap=plt.cm.gray), plt.axis('off'), plt.title('Canny filter, $\sigma=1$', fontsize=20)
plt.subplot(133), plt.imshow(edges2, cmap=plt.cm.gray), plt.axis('off'), plt.title('Canny filter, $\sigma=3$', fontsize=20)

fig.tight_layout()

plt.show()
```

## Cell 7

```python
import numpy as np
from scipy import ndimage, misc
import matplotlib.pyplot as plt
from skimage.color import rgb2gray

def any_neighbor_zero(img, i, j):
    for k in range(-1,2):
      for l in range(-1,2):
         if img[i+k, j+k] == 0:
            return True
    return False

def zero_crossing(img):
  img[img > 0] = 1
  img[img < 0] = 0
  out_img = np.zeros(img.shape)
  for i in range(1,img.shape[0]-1):
    for j in range(1,img.shape[1]-1):
      if img[i,j] > 0 and any_neighbor_zero(img, i, j):
        out_img[i,j] = 255
  return out_img

img = rgb2gray(imread('images/tiger.png'))

print(np.max(img))
fig = plt.figure(figsize=(25,15))
plt.gray() # show the filtered result in grayscale
for sigma in range(2,10, 2):
    plt.subplot(2,2,int(sigma/2))
    result = ndimage.gaussian_laplace(img, sigma=sigma)
    result = zero_crossing(result)
    plt.imshow(result)
    plt.axis('off')
    plt.title('LoG with zero-crossing, sigma=' + str(sigma), size=30)

plt.tight_layout()
plt.show()
```

## Cell 8

```python
#% matplotlib inline
import pywt
from skimage.io import imread
from skimage.color import rgb2gray
from skimage.filters import threshold_otsu
import matplotlib.pylab as plt
# Load image
original = rgb2gray(imread('images/ed-deir.png'))
#original = pywt.data.camera()
# Wavelet transform of image, and plot approximation and details
titles = ['Approximation', ' Horizontal detail', 'Vertical detail', 'Diagonal detail']
coeffs2 = pywt.dwt2(original, 'haar')
LL, (LH, HL, HH) = coeffs2
fig = plt.figure(figsize=(15, 12))
for i, a in enumerate([LL, LH, HL, HH]):
    ax = fig.add_subplot(2, 2, i + 1)
    a = abs(a)
    #a = np.clip(a, 0, 1)
    if i > 0:
        th = threshold_otsu(a)
        a[a > th] = 1
        a[a <= th] = 0
    ax.imshow(a, interpolation="nearest", cmap=plt.cm.gray)
    ax.set_title(titles[i], fontsize=20)
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout()
plt.show()
```

### Edge Detection with Anisotropic Diffusion

## Cell 10

```python
from medpy.filter.smoothing import anisotropic_diffusion

from skimage.util import random_noise
import matplotlib.pylab as plt
from skimage.color import rgb2gray
from skimage.io import imread
import numpy as np

img = rgb2gray(imread('images/colosseum.png'))
plt.figure(figsize=(20,10))
plt.gray()
plt.subplots_adjust(0,0,1,1,0.05,0.05)
plt.subplot(121), plt.imshow(img), plt.axis('off'), plt.title('Original', size=20)
diff_out = anisotropic_diffusion(img, niter=50, kappa=20, option=1)
plt.subplot(122), plt.imshow(np.clip(diff_out-img,0,1)), plt.axis('off')
plt.title(r'Edges with Anisotropic Diffusion (Perona Malik, $\kappa=20$)', size=20)
plt.show()
```

### Image Denoising with Denoising Autoencoder

## Cell 12

```python
import torchvision 
import matplotlib
import sklearn
import torch, numpy as np
print(np.__version__, torch.__version__, matplotlib.__version__, sklearn.__version__) #torchvision.__version__, 
```

### Image Denoising with Principal Component Analysis (PCA), Discrete Fourier / Wavelet Tranform (FFT, DWT)

## Cell 14

```python
import numpy as np
from numpy.random import RandomState
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_olivetti_faces
from sklearn import decomposition
from skimage.util import random_noise
from skimage import img_as_float
from time import time
import scipy.fftpack as fp
import pywt

n_components = 50 # 256
image_shape = (64, 64)
rng = RandomState(0)

dataset = fetch_olivetti_faces(shuffle=True, random_state=rng)
original = img_as_float(dataset.data)
faces = original.copy()
print(faces.shape)

n_samples, n_features = faces.shape
#mean_face = faces.mean(axis=0)
#faces = faces - mean_face
faces = random_noise(faces, var=0.005)

estimator = decomposition.PCA(n_components=n_components, svd_solver='randomized', whiten=True)
print("Extracting the top %d PCs..." % (n_components))
t0 = time()
faces_recons = estimator.inverse_transform(estimator.fit_transform(faces)) #.T #+ mean_face #.T
train_time = (time() - t0)
print("done in %0.3fs" % train_time)

indices = np.random.choice(n_samples, 5, replace=False)
plt.figure(figsize=(20,4))
for i in range(len(indices)):
    plt.subplot(1,5,i+1), plt.imshow(np.reshape(original[indices[i],:], image_shape)), plt.axis('off')
plt.suptitle('Original', size=25)
plt.show()

#faces = faces + mean_face
plt.figure(figsize=(20,4))
for i in range(len(indices)):
    plt.subplot(1,5,i+1), plt.imshow(np.reshape(faces[indices[i],:], image_shape)), plt.axis('off')
plt.suptitle('Noisy', size=25)
plt.show()

plt.figure(figsize=(20,4))
for i in range(len(indices)):
    plt.subplot(1,5,i+1), plt.imshow(np.reshape(faces_recons[indices[i],:], image_shape)), plt.axis('off')
plt.suptitle('PCA reconstruction with {} components (eigenfaces)'.format(n_components), size=25)
plt.show()

n_components = 30 
plt.figure(figsize=(20,4))
for i in range(len(indices)):
    freq = fp.fftshift(fp.fft2((np.reshape(faces[indices[i],:], image_shape)).astype(float)))
    freq[:freq.shape[0]//2 - n_components//2,:] = freq[freq.shape[0]//2 + n_components//2:,:] = 0
    freq[:, :freq.shape[1]//2 - n_components//2] = freq[:, freq.shape[1]//2 + n_components//2:] = 0
    plt.subplot(1,5,i+1), plt.imshow(fp.ifft2(fp.ifftshift(freq)).real), plt.axis('off')
plt.suptitle('FFT LPF reconstruction with {} basis vectors'.format(n_components), size=25)
plt.show()

plt.figure(figsize=(20,4))
wavelet = pywt.Wavelet('haar')
for i in range(len(indices)):
    wavelet_coeffs = pywt.wavedec2((np.reshape(faces[indices[i],:], image_shape)).astype(float), wavelet)
    plt.subplot(1,5,i+1), plt.imshow(pywt.waverec2(wavelet_coeffs[:-1], wavelet)), plt.axis('off')
plt.suptitle('Wavelet reconstruction with {} subbands'.format(len(wavelet_coeffs)-1), size=25)
plt.show()
```

### Gradient Blending

## Cell 16

```python
import cv2
print(cv2.__version__) # make sure the major version of OpenCV is 3
# 3.4.2
import numpy as np
# read source and destination images
src = cv2.imread("images/liberty.png")
dst = cv2.imread("images/victoria.png")
# read the mask image
src_mask = cv2.imread("images/cmask.png")
print(src.shape, dst.shape, src_mask.shape)
# (480, 360, 3) (576, 768, 3) (480, 360, 3)
# this is where the CENTER of the airplane will be placed
center = (275,250) 
# clone seamlessly.
output = cv2.seamlessClone(src, dst, src_mask, center, cv2.MIXED_CLONE)
# save result
cv2.imwrite("images/liberty_victoria.png", output)
```

![](images/gradient_out.png)

### Improving Image Contrast

## Cell 19

```python
import numpy as np
import matplotlib.pylab as plt
from skimage.io import imread
from skimage.exposure import equalize_hist, equalize_adapthist

def plot_image(image, title):
    plt.imshow(image)
    plt.title(title, size=20)
    plt.axis('off')
    
def plot_hist(img):
    colors = ['r', 'g', 'b']
    cdf = np.zeros((256,3))
    for i in range(3):
        hist, bins = np.histogram(img.flatten(), bins=256, density=True)
        cdf[...,i] = hist.cumsum()
        cdf_normalized = cdf[...,i] * hist.max() / cdf.max()
        plt.plot(cdf_normalized, color = colors[i], label='cdf ({})'.format(colors[i]))
        #plt.hist(img[...,i].flatten(),256,[0,256], color = colors[i], density=True)
        binWidth = bins[1] - bins[0]
        plt.bar(bins[:-1], hist*binWidth, binWidth, label='hist ({})'.format(colors[i]))
        plt.xlim([0,256])
    plt.legend(loc = 'upper left')
    return cdf

img = imread('images/train.png')
#print(np.max(img))

plt.figure(figsize=(20,40))
#plt.gray()

plt.subplot(421), plot_image(img, 'Original Image')
plt.subplot(422) 
cdf = plot_hist(img)

img2 = np.copy(img)
for i in range(3):
    cdf_m = np.ma.masked_equal(cdf[...,i],0)
    cdf_m = (cdf_m - cdf_m.min())*255/(cdf_m.max()-cdf_m.min())
    #cdf_m = 255 * cdf / cdf[-1] # normalize
    cdf2 = np.ma.filled(cdf_m,0).astype('uint8')
    img2[...,i] = cdf2[img[...,i]]

plt.subplot(423), plot_image(img2, 'Hist. Equalized')
plt.subplot(424), plot_hist(img2)

equ = (255*equalize_hist(img)).astype(np.uint8)
plt.subplot(425), plot_image(equ, 'Hist. Equalized (scikit-image)')
plt.subplot(426), plot_hist(equ)


equ = (255*equalize_adapthist(img)).astype(np.uint8)
plt.subplot(427), plot_image(equ, 'Adaptive Hist. Equalized (scikit-image)')
plt.subplot(428), plot_hist(equ)

plt.savefig('images/hist_out.png', bbox_inches='tight', pad_inches=0)

plt.show()
```

### Image Denoising with Anisotropic Diffusion

## Cell 21

```python
from medpy.filter.smoothing import anisotropic_diffusion
from skimage.util import random_noise
import matplotlib.pylab as plt
from skimage.color import rgb2gray
from skimage.io import imread
import numpy as np

img = rgb2gray(imread('images/cameraman.png'))
noisy = random_noise(img, var=0.01)
noisy = np.clip(noisy, 0, 1)
plt.figure(figsize=(15,15))
plt.gray()
plt.subplots_adjust(0,0,1,1,0.05,0.05)
plt.subplot(221), plt.imshow(img), plt.axis('off'), plt.title('Original', size=20)
plt.subplot(222), plt.imshow(noisy), plt.axis('off'), plt.title('Noisy', size=20)
diff_out = anisotropic_diffusion(noisy, niter=20, kappa=20, option=1)
plt.subplot(223), plt.imshow(diff_out), plt.axis('off'), plt.title(r'Anisotropic Diffusion (Perona Malik eq 1, iter=20, $\kappa=20$)', size=18)
diff_out = anisotropic_diffusion(noisy, niter=50, kappa=100, option=2)
plt.subplot(224), plt.imshow(diff_out), plt.axis('off'), plt.title(r'Anisotropic Diffusion (Perona Malik eq 2, iter=50, $\kappa=50$)', size=18)
plt.show()
```

## Cell 22

```python
img = imread('images/coin_orig.jpg')
plt.imshow(img)
plt.plot()
```

# Motion Blur

## Cell 24

```python
import numpy as np
import cv2
from skimage import img_as_ubyte
import matplotlib.pyplot as plt

# f(x,y), input image in spatial domain
f = cv2.imread('images/coin_orig.jpg', 0)

f = f/f.max() # normalize

# F(u,v), image in frequency domain
F = np.fft.fft2(f)

plt.imshow(np.log1p(np.abs(F)), cmap='gray')
plt.axis('off')
plt.show()

# H(u,v), motion blur function in frequency domain
# Create matrix H (motion blur function H(u,v))
M,N = F.shape 
H = np.zeros((M+1,N+1), dtype=np.complex128) # +1 to avoid zero division

# Motion blur parameters
T = 0.9 # duration of exposure
a = 0 # vertical motion
b = 0.09 # horizontal motion

# Fill matrix H
for u in range(1,M+1):
    for v in range(1,N+1):
        s = np.pi*(u*a + v*b)
        H[u,v] = (T/s) * np.sin(s) * np.exp(-1j*s)

# index slicing
H = H[1:,1:]     
   
# G(u,v), blurred image in frequency domain
G = H * F

# g(x,y), blurred image in spatial domain
g = np.fft.ifft2(G)
g = np.abs(g)

blur = img_as_ubyte(g) # if you want to save the image

plt.imshow(blur)
plt.axis('off')
plt.show()
```

# Add noise

## Cell 26

```python
noisy = random_noise(blur, var=0.001)
# noisy = np.clip(noisy, 0, 1)
plt.imshow(noisy)
plt.plot()
```

# Даалгавар 1 Image denoising
noisy зурагыг ашиглан анхны зургыг сэргээх буюу шуугианыг багасгах, арилгах.

## Cell 28

```python
import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage.restoration import denoise_nl_means, estimate_sigma
from skimage import img_as_float

# --- 0) Зам: таны анхны зураг ---
orig_path = 'images/coin_orig.jpg'

# --- 1) Анхны зургийг уншаад саарал болгоно (noisy чинь 2D тул) ---
orig_bgr = cv2.imread(orig_path)                 # color BGR
orig_gray = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
orig_gray = orig_gray / 255.0                    # [0,1]

# --- 2) noisy массивыг [0,1] float болгох ---
noisy_f = img_as_float(noisy)                    # таны өмнө үүсгэсэн noisy-г ашиглана

# Хэмжээ тааруулах (хэрвээ өөр байвал төв хэсгийг тааруулна эсвэл resize)
H = min(orig_gray.shape[0], noisy_f.shape[0])
W = min(orig_gray.shape[1], noisy_f.shape[1])
orig_g = orig_gray[:H, :W]
noisy_g = noisy_f[:H, :W]

# --- 3) Non-Local Means denoising (Gaussian-т шумд сайн) ---
sigma_est = np.mean(estimate_sigma(noisy_g, channel_axis=None))
h = 0.8 * sigma_est

denoised = denoise_nl_means(
    noisy_g,
    h=h,
    patch_size=5,
    patch_distance=6,
    fast_mode=True,
    channel_axis=None
)

# --- 4) Нарийвчлал (1 - MAE) * 100: анхны (orig_g) -тай харьцуулна ---
mae = np.mean(np.abs(denoised - orig_g))
accuracy = (1.0 - mae) * 100.0
print("{0:.2f}%".format(accuracy))

# Хэрэв таны өмнөх 3-сувагтай томъёог ашиглахыг хүсвэл,
# denoised-ийг 3 сувагт хувиргаад BGR анхны өнгөтэй харьцуулж болно:
# den3 = np.dstack([denoised]*3)
# orig3 = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)/255.0
# H = min(den3.shape[0], orig3.shape[0]); W = min(den3.shape[1], orig3.shape[1])
# mae3 = np.mean(np.abs(den3[:H,:W] - orig3[:H,:W]))
# print("{0:.2f}%".format((1.0 - mae3)*100.0))

# --- 5) Дүрслэх ---
plt.figure(figsize=(12,4))
plt.subplot(1,3,1); plt.title("Original (gray)"); plt.imshow(orig_g, cmap='gray'); plt.axis('off')
plt.subplot(1,3,2); plt.title("Noisy");           plt.imshow(noisy_g, cmap='gray'); plt.axis('off')
plt.subplot(1,3,3); plt.title("Denoised");        plt.imshow(denoised, cmap='gray'); plt.axis('off')
plt.tight_layout(); plt.show() 




```

# Даалгавар 2 Image enhancement Demotion blur

## Cell 30

```python
import numpy as np
import cv2
import matplotlib.pyplot as plt



# -----------ү----------------
# 0) Оролт зураг унших + GRAY болгох (эхлээд!)
# ---------------------------
orig_path = 'images/coin_orig.jpg'
try:
    orig_bgr = cv2.imread(orig_path)
    if orig_bgr is None:
        raise FileNotFoundError
except:
    orig_path = ("")
    orig_bgr = cv2.imread(orig_path)

# >>> ЭНД НЭМЭЛТ: эхлээд саарал болгоод float [0,1] рүү хувиргана
img_gray = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0  # (H,W), 1-сувгийн
H, W = img_gray.shape[:2]
gray_u8 = (img_gray * 255).astype(np.uint8)   # OpenCV функцүүдэд хэрэгтэй (u8)

# ---------------------------------------
# 1) "Цаас" (хамгийн том дөрвөлжин контур) олох — GRAY дээр
# ---------------------------------------
def find_document_quad(gray_img_u8):
    g = cv2.GaussianBlur(gray_img_u8, (5,5), 0)
    edges = cv2.Canny(g, 60, 160)
    kernel = np.ones((3,3), np.uint8)
    edges = cv2.dilate(edges, kernel, 1)
    edges = cv2.erode(edges, kernel, 1)

    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    quad = None
    best_area = 0
    for c in cnts:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            area = cv2.contourArea(approx)
            if area > best_area:
                best_area = area
                quad = approx.reshape(4,2)

    if quad is None:
        pad_y = int(0.15 * H)
        pad_x = int(0.15 * W)
        quad = np.array([
            [pad_x, pad_y],
            [W - pad_x - 1, pad_y],
            [W - pad_x - 1, H - pad_y - 1],
            [pad_x, H - pad_y - 1]
        ], dtype=np.int32)
    return quad

quad = find_document_quad(gray_u8)

# ---------------------------------------
# 2) Зөөлөн маск үүсгээд гадна орчныг blur хийх — бүгд GRAY дээр
# ---------------------------------------
mask = np.zeros((H, W), dtype=np.float32)
cv2.fillConvexPoly(mask, quad.astype(np.int32), 1.0)
mask = cv2.GaussianBlur(mask, (21,21), 0)
mask = np.clip(mask, 0.0, 1.0)

# Гадна орчны blur (gray)
blurred_bg = cv2.GaussianBlur((img_gray*255).astype(np.uint8), (25,25), 0).astype(np.float32)/255.0

# Композ: дотор=ориг gray, гадна=blur gray
demotion_gray = mask * img_gray + (1.0 - mask) * blurred_bg
demotion_gray = np.clip(demotion_gray, 0.0, 1.0)  # (H,W), 1-сувгийн

# ---------------------------------------
# 3) ACCURACY – GRAY дээр
# ---------------------------------------
# анхны gray (img_gray) vs demotion_gray
accuracy = np.sum(np.abs(img_gray - demotion_gray)) / (H * W)  # MAE
print("{0:.2f}%".format(100 - accuracy*100))  # илүү ойлгомжтой хувилбар

# ---------------------------------------
# 4) Харьцуулж харах (GRAY)
# ---------------------------------------
plt.figure(figsize=(12,4))
plt.subplot(1,3,1); plt.title(" (gray)"); plt.imshow(img_gray, cmap='gray'); plt.axis('off')
show_quad = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)
cv2.polylines(show_quad, [quad.astype(np.int32)], True, (255,255,0), 2)
plt.subplot(1,3,2); plt.title("Detected paper"); plt.imshow(show_quad); plt.axis('off')
plt.subplot(1,3,3); plt.title("Demotion (bg blurred, gray)"); plt.imshow(demotion_gray, cmap='gray'); plt.axis('off')
plt.tight_layout(); plt.show()
 

```

# Даалгавар 3 Сэргээсэн зургийг perspectiveTransform хийж бичгийн заасыг дүрслэх
Лаборатори 2,3

## Cell 32

```python
import numpy as np
import cv2
import matplotlib.pyplot as plt

# ---------------------------
# 0) Оролт (RGB ба GRAY бэлдэх)
# ---------------------------
try:
    base_rgb = demotion_gray.copy()  # хэрэв танд ийм хувьсагч байгаа бол
    if base_rgb.ndim == 2:  # grayscale байвал RGB болгоно
        base_rgb = np.dstack([base_rgb]*3)
except NameError:
    orig_path = 'images/coin_orig.jpg'
    tmp = cv2.imread(orig_path)
    if tmp is None:
        tmp = cv2.imread('')
    base_rgb = cv2.cvtColor(tmp, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

# grayscale (0..1)
gray = cv2.cvtColor((base_rgb*255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

# ---------------------------
# 1) Баримтын дөрвөлжин (цаас) олох – илүү найдвартай хувилбар
# ---------------------------
def find_document_quad_strong(gray01):
    """
    Саарал [0,1] зургийн дотроос гаднах хамгийн том 4-өнцөгт хэлбэр (цаас)-ыг буцаана.
    Шууд 4-өнцөг олдохгүй бол minAreaRect-р нөхнө.
    """
    H, W = gray01.shape[:2]
    g8 = (np.clip(gray01, 0, 1)*255).astype(np.uint8)

    # 1) Adaptive threshold (цаас + орчны ялгаа) → morphology
    th = cv2.adaptiveThreshold(g8, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY, 21, 15)
    th = 255 - th  # цаасыг цайвар гэж үзээд инверслэнэ
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8), iterations=1)

    # 2) Canny ирмэг
    edges = cv2.Canny(g8, 60, 160)
    edges = cv2.dilate(edges, np.ones((3,3), np.uint8), 1)

    # 3) Нэгдсэн маск
    combo = cv2.bitwise_or(th, edges)

    # 4) Гадна контуруудаас хамгийн том талбайтайг сонгох
    cnts, _ = cv2.findContours(combo, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        # fallback: бүх зургийн хүрээ
        return np.array([[0,0],[W-1,0],[W-1,H-1],[0,H-1]], dtype=np.float32)

    cnt = max(cnts, key=cv2.contourArea)
    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

    if len(approx) == 4:
        quad = approx.reshape(4,2).astype(np.float32)
    else:
        # 4 цэг болж чадахгүй бол minAreaRect ашиглан тэгш өнцөгт хайрцаг үүсгэнэ
        rect = cv2.minAreaRect(cnt)     # (center, (w,h), angle)
        box  = cv2.boxPoints(rect)      # 4x2
        quad = box.astype(np.float32)

    return quad

def order_points(pts):
    pts = pts.astype(np.float32)
    rect = np.zeros((4,2), dtype="float32")
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    rect[0] = pts[np.argmin(s)]      # TL
    rect[2] = pts[np.argmax(s)]      # BR
    rect[1] = pts[np.argmin(diff)]   # TR
    rect[3] = pts[np.argmax(diff)]   # BL
    return rect

# ---------------------------
# 2) Perspective transform (upright/дээш харсан болгохтай хамт)
# ---------------------------
def warp_document_upright(img_rgb01, quad_pts, keep_aspect=True, target_long=1200):
    """
    quad_pts (4x2) → дүрсийг тэгшлэн, дээшээ дээд ирмэгтэй болгож perspective warp хийнэ.
    keep_aspect=True бол оролтын дөрвөлжний харьцааг хадгалж, урт тал=target_long болгож хэмжинэ.
    """
    rect = order_points(quad_pts)  # TL,TR,BR,BL
    (tl, tr, br, bl) = rect

    # Оролтын дөрвөлжний талуудын урт
    widthA  = np.linalg.norm(br - bl)
    widthB  = np.linalg.norm(tr - tl)
    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    w = max(int(widthA), int(widthB))
    h = max(int(heightA), int(heightB))

    # Дээд ирмэгийг олж зөв чиглүүлэх:
    # TL->TR нь "дээд" ирмэг гэж үзнэ. Хэрэв доод тал руу харсан мэт санагдвал эргүүлнэ.
    # (Энд order_points аль хэдийн TL,TR,BR,BL болгосон тул дээд ирмэг зөв байгаа.)
    # Хэвтээ чиглэлийг барихын тулд гаралтын координатыг стандарт байрлалд өгнө.
    if keep_aspect:
        # aspect хадгалах: урт талыг target_long болгоод нөгөө талыг харьцаагаар
        if w >= h:
            outW = target_long
            outH = int(round(target_long * (h / max(w,1))))
        else:
            outH = target_long
            outW = int(round(target_long * (w / max(h,1))))
    else:
        outW, outH = w, h

    dst = np.array([
        [0,      0     ],   # TL
        [outW-1, 0     ],   # TR
        [outW-1, outH-1],   # BR
        [0,      outH-1],   # BL
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective((img_rgb01*255).astype(np.uint8),
                                 M, (outW, outH),
                                 flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
    warped = warped.astype(np.float32)/255.0

    # Хэрэв өндөр < өргөн бол (ландшафт) – “дээш босгож” харагдуулахын тулд 90° эргүүлэх сонголт
    # Хэрвээ та заавал босоо (portrait) болгохыг хүсвэл доорхыг идэвхжүүлээрэй:
    # if warped.shape[0] < warped.shape[1]:
    #     warped = np.rot90(warped, k=1).copy()

    return warped, M, rect, (outW, outH)

# ---------------------------
# 3) Гүйцэтгэх
# ---------------------------
quad = find_document_quad_strong(gray)

# Хүрээг жаахан төв рүү татаж artifact-аа багасгахыг хүсвэл scale<1 хийж болно:
def shrink_quad(quad_pts, scale=0.98):
    c = quad_pts.mean(axis=0, keepdims=True)
    return (c + (quad_pts - c)*scale).astype(np.float32)

quad_shrunk = shrink_quad(quad, scale=0.985)

warped_rgb, M, rect_ordered, out_size = warp_document_upright(base_rgb, quad_shrunk,
                                                              keep_aspect=True, target_long=1400)

warped_gray = cv2.cvtColor((warped_rgb*255).astype(np.uint8), cv2.COLOR_RGB2GRAY)

# ---------------------------
# 4) Дүрслэл
# ---------------------------
vis_input = (base_rgb*255).astype(np.uint8).copy()
vis_input = cv2.cvtColor(vis_input, cv2.COLOR_RGB2BGR)
cv2.polylines(vis_input, [quad_shrunk.astype(np.int32)], True, (0,255,0), 3)

plt.figure(figsize=(14,8))
plt.subplot(2,3,1); plt.title("Input (RGB)");             plt.imshow(base_rgb); plt.axis('off')
plt.subplot(2,3,2); plt.title("Mask (adaptive/Canny)");    # зөвхөн харуулах зорилгоор дахин гаргаж авна
combo_show = cv2.bitwise_or(
    cv2.adaptiveThreshold((gray*255).astype(np.uint8), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                          cv2.THRESH_BINARY, 21, 15),
    cv2.Canny((gray*255).astype(np.uint8), 60, 160)
) 
plt.imshow(combo_show, cmap='gray'); plt.axis('off')
plt.subplot(2,3,3); plt.title("Detected quad");            plt.imshow(cv2.cvtColor(vis_input, cv2.COLOR_BGR2RGB)); plt.axis('off')
plt.subplot(2,3,4); plt.title("Warped (upright)");         plt.imshow(warped_rgb); plt.axis('off')
plt.subplot(2,3,5); plt.title("Warped (gray)");            plt.imshow(warped_gray, cmap='gray'); plt.axis('off')
plt.subplot(2,3,6); plt.title(f"Output size: {out_size}"); plt.imshow(warped_rgb); plt.axis('off')
plt.tight_layout(); plt.show()
```


Лаборатори 2,

## Cell 34

```python
import numpy as np
import cv2
import matplotlib.pyplot as plt

# ---- 0) Input ----
img_rgb = (np.clip(warped_rgb,0,1)*255).astype(np.uint8)
H, W = img_rgb.shape[:2]

# ---- 1) ΔE (Lab) ----
lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
L, A, B = lab[:,:,0], lab[:,:,1], lab[:,:,2]

# Дэвсгэрийн өнгийг хүрээний зурваснаас авна
m = int(0.06*min(H,W))  # 6% border
border = np.zeros((H,W), np.uint8)
border[:m,:] = 1; border[-m:,:] = 1; border[:, :m] = 1; border[:, -m:] = 1

L0, A0, B0 = np.median(L[border==1]), np.median(A[border==1]), np.median(B[border==1])
dE = np.sqrt((L-L0)**2 + (A-A0)**2 + (B-B0)**2)

# ---- 2) ΔE-д босго тохируулах (маск НЭМЭХГҮЙ) ----
mu = float(np.mean(dE[border==1]))
sd = float(np.std(dE[border==1]) + 1e-6)
k  = 3.2   # 3.0–3.8 орчимд тохируулж болно
tau = max(5.0, mu + k*sd)

de_bin = (dE > tau).astype(np.uint8)*255

# Зөөлөн морфологи: жижиг нүх бөглөөд, ирмэгийг тэгшилнэ
de_bin = cv2.morphologyEx(de_bin, cv2.MORPH_OPEN,  np.ones((3,3),np.uint8), iterations=1)
de_bin = cv2.morphologyEx(de_bin, cv2.MORPH_CLOSE, np.ones((7,7),np.uint8), iterations=2)

# ---- 3) Контур → төв/радиус (ΔE-ээс шууд) ----
cnts, _ = cv2.findContours(de_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

min_r = max(10, int(0.02*min(H,W)))
max_r = int(0.30*min(H,W))

coins = []  # (cx,cy,r, meanΔE)
for c in cnts:
    area = cv2.contourArea(c)
    if area < 200: 
        continue

    (xc,yc), rr = cv2.minEnclosingCircle(c)
    xc,yc,rr = float(xc), float(yc), float(rr)
    if not (min_r <= rr <= max_r):
        continue
    if not (5 < xc < W-5 and 5 < yc < H-5):
        continue

    # ΔE дундаж нь хангалттай өндөр (өнгөөр дэвсгэрээс ялгарах) байх ёстой
    mask_c = np.zeros((H,W), np.uint8)
    cv2.drawContours(mask_c, [c], -1, 1, -1)
    mean_dE = float(dE[mask_c==1].mean()) if np.any(mask_c) else 0.0
    if mean_dE < (mu + 2.6*sd):   # зөвхөн ӨНГӨНИЙ босго (shape mask биш)
        continue

    coins.append((xc,yc,rr,mean_dE))

# ---- 4) Хамгийн доод сул дугуйнаас хамгаалах (ΔE бага бол унагана) ----
if coins:
    bottom_i = int(np.argmax([cy for (_,cy,_,_) in coins]))
    bx,by,br,bmean = coins[bottom_i]
    if bmean < (mu + 3.0*sd):
        coins.pop(bottom_i)

# ---- 5) Хэвлэл, дүрслэл ----
print(f"Илэрсэн зоос: {len(coins)}")
for i,(cx,cy,r,mdE) in enumerate(sorted(coins, key=lambda x:(x[1],x[0])), start=1):
    print(f"{i:02d}) center=({int(cx)},{int(cy)}), r={int(r)}, meanΔE={mdE:.2f}")

vis = img_rgb.copy()
for i,(cx,cy,r,mdE) in enumerate(coins, start=1):
    cv2.circle(vis, (int(cx),int(cy)), int(r), (0,255,0), 3, cv2.LINE_AA)
    cv2.circle(vis, (int(cx),int(cy)), 2, (0,255,0), -1, cv2.LINE_AA)
    cv2.putText(vis, str(i), (int(cx)+6, int(cy)-6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2, cv2.LINE_AA)

plt.figure(figsize=(15,6))
plt.subplot(1,3,1); plt.title("ΔE map");  plt.imshow(dE, cmap='magma'); plt.axis('off')
plt.subplot(1,3,2); plt.title("ΔE > τ");  plt.imshow(de_bin, cmap='gray'); plt.axis('off')
plt.subplot(1,3,3); plt.title(f"Coins: {len(coins)}"); plt.imshow(vis); plt.axis('off')
plt.tight_layout(); plt.show()
```

# Даалгавар 5 Тодорхойлсон зоосууд хоорондын зайг тодорхойлох

https://pyimagesearch.com/2016/04/04/measuring-distance-between-objects-in-an-image-with-opencv/

Reference object size = 22.6 mm япон улсын 100 еэний мөнгөн зоос

зайг хэмжсэн зураг дүрслэн болон хэмжилтийн үр дүнгүүдийг хүснэгтэнд бөглөн алдааг тооцоолон илгээнэ үү

## Cell 36

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

# --- 0) Таны илэрсэн coins_final-г ашиглая ---
# coins_final = [(cx, cy, r, ...), ...]  # өмнөх илрүүлэлтээсээ
# Жишээ болгон энд шууд өгөгдлийг орлуулна:
coins_final = [
    (100, 400, 57),  # left-bottom coin (reference)
    (120, 250, 56),
    (200, 180, 57),
    (300, 200, 57),
    (400, 220, 57),
    (280, 330, 57),
    (450, 400, 57)
]

# --- 1) Pixel -> cm scale ---
# Бодит диаметр (жишээ нь 2.5 см)
real_diameter_cm = 2.5
# Дундаж радиусаар scale авъя
avg_radius = np.mean([r for (_,_,r) in coins_final])
px_per_cm = (2*avg_radius) / real_diameter_cm

# --- 2) Reference coin (зүүн доодыг сонгоё: y хамгийн ихтэй нь) ---
ref_idx = int(np.argmax([y for (x,y,r) in coins_final]))
x0, y0, r0 = coins_final[ref_idx]

# --- 3) Distance тооцоолол ---
distances = []
for i,(x,y,r) in enumerate(coins_final):
    if i == ref_idx:
        continue
    d_px = np.sqrt((x-x0)**2 + (y-y0)**2)
    d_cm = d_px / px_per_cm
    distances.append((i, d_cm, (x,y)))

# --- 4) Дүрслэл ---
img = cv2.imread("images/calibrated.jpg")
vis = img.copy()
for (i,d_cm,(x,y)) in distances:
    cv2.line(vis, (int(x0),int(y0)), (int(x),int(y)), (255,0,0), 2)
    cv2.putText(vis, f"{d_cm:.1f}cm", (int((x+x0)/2), int((y+y0)/2)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)

for (x,y,r) in coins_final:
    cv2.circle(vis, (int(x),int(y)), int(r), (0,255,0), 2)
    cv2.circle(vis, (int(x),int(y)), 3, (0,0,255), -1)

plt.figure(figsize=(10,7))
plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.show()

# --- 5) Print results ---
print("Reference coin (index {} at ({},{}))".format(ref_idx, int(x0), int(y0)))
for (i,d_cm,(x,y)) in distances:
    print(f"→ Coin {i} at ({int(x)},{int(y)}) : {d_cm:.2f} cm")
```

## Cell 37

```python
# =========================
#  Зоос хоорондын ЗАЙ (см)
#  coins = [(cx,cy,r, ...), ...]  # таны өмнөх илрүүлэлтээс
#  warped_rgb            # таны warp хийсэн зураг
#  out_size              # warp_document_upright() буцаасан (outW, outH)
# =========================
import numpy as np
import cv2
import matplotlib.pyplot as plt

img = (np.clip(warped_rgb,0,1)*255).astype(np.uint8)
H, W = img.shape[:2]

# ---- 1) Масштаб тогтоох ----
assume_a4 = True          # A4 гэж үзэх бол True, үгүй бол False болгоод coin_real_diameter_cm-г заа
coin_real_diameter_cm = 2.5  # fallback хэлбэр (assume_a4=False үед хэрэглэнэ)

if assume_a4:
    # A4: 210 x 297 мм  (аль талыг урт/богино гэдгийг warp гарцын харьцаагаар шийднэ)
    a4_short_mm, a4_long_mm = 210.0, 297.0
    outW, outH = out_size   # warp гарцын пиксел хэмжээ
    if outW >= outH:
        px_per_mm = outW / a4_long_mm   # урт тал = 297 мм
        # (богино тал = 210 мм → outH/210 ойролцоо байх ёстой)
    else:
        px_per_mm = outH / a4_long_mm
    px_per_cm = px_per_mm * 10.0
else:
    # Зоосны бодит диаметр мэдэгдэж байгаа гэж үзээд дундаж радиусаар масштабыг авна
    avg_r = np.mean([r for (cx,cy,r,*_) in coins])
    px_per_cm = (2.0*avg_r) / coin_real_diameter_cm

# ---- 2) Reference (зүүн-доод зоос) сонгох ----
# доод мөр: y хамгийн ихтэй; хэрэв олон байвал x хамгийн бага нь (зүүн)
ys = np.array([cy for (cx,cy,_,*_) in coins], dtype=float)
xs = np.array([cx for (cx,cy,_,*_) in coins], dtype=float)

ymax = ys.max()
row_tol = 0.05 * H                         # доод мөр гэж үзэх босго (зургийн 5%)
cand = np.where(ys > ymax - row_tol)[0]    # доод мөр дотроос
ref_idx = int(cand[np.argmin(xs[cand])])   # хамгийн зүүн нь
x0, y0, r0, *_ = coins[ref_idx]

# ---- 3) Зай тооцоолол (см) ----
dist_list = []
for i,(x,y,r,*_) in enumerate(coins):
    if i == ref_idx: 
        continue
    d_px = float(np.hypot(x - x0, y - y0))
    d_cm = d_px / px_per_cm
    dist_list.append((i, d_cm, (x,y)))

# ---- 4) Дүрслэл ----
vis = img.copy()
vis = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)

# хайрцаг/төвүүд
for i,(cx,cy,r,*_) in enumerate(coins):
    cv2.circle(vis, (int(cx),int(cy)), int(r), (0,255,0), 2, cv2.LINE_AA)
    cv2.circle(vis, (int(cx),int(cy)), 3, (255,0,0), -1, cv2.LINE_AA)

# reference-ийг тод тэмдэглэе
cv2.circle(vis, (int(x0),int(y0)), int(r0)+4, (255,0,255), 2, cv2.LINE_AA)

# шугам ба шошго
for (i, d_cm, (x,y)) in dist_list:
    midx, midy = int((x+x0)/2), int((y+y0)/2)
    cv2.line(vis, (int(x0),int(y0)), (int(x),int(y)), (255,0,0), 2, cv2.LINE_AA)
    cv2.putText(vis, f"{d_cm:.1f}cm", (midx, midy),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2, cv2.LINE_AA)

plt.figure(figsize=(10,7))
plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
plt.axis('off'); plt.title("Distances from bottom-left coin (cm)")
plt.show()

# ---- 5) Консол дээр жагсаалт ----
print(f"Reference coin index={ref_idx} at ({int(x0)},{int(y0)})")
for (i, d_cm, (x,y)) in dist_list:
    print(f"→ coin {i} at ({int(x)},{int(y)}): {d_cm:.2f} cm")
```

## Cell 38

```python
img = imread('images/calibrated.jpg')
plt.imshow(img)
plt.show()
```

# Result
Ground truth бодит амьдрал дээрхи хэмжсэн зай

Calculated distance тооцоолж олсон зай

Loss алдаа

| Objects | Calculated distance[cm] |Ground truth[cm]|Loss [cm]|
|---------|------------------------------------------------|------|-----|
| 1-2     | 9.3                                            | 11.7 | 2.4 |
| 1-3     | 8.4                                            | 9.5  | 1.1 |
| 1-4     | 15.7                                           | 19.7 | 4.0 |
| 1-5     | 12.5                                           | 13.8 | 1.3 |
| 1-6     | 15.8                                           | 18.5 | 2.7 |
| 1-7     | 22                                             | 28   | 6   |
| 1-8     | 21.6                                           | 23.5 | 2.1 |

# Хугацаа 3 долоо хоног

овог нэр:

код:

# Дүгнэлт (300 хүртэлх үгтэй)


