# 2026_computer_vision/FCS322Laboratory34/Laboratory4.ipynb

Source notebook: [`2026_computer_vision/FCS322Laboratory34/Laboratory4.ipynb`](../2026_computer_vision/FCS322Laboratory34/Laboratory4.ipynb)

# F.CS322 Computer vision Laboratory 3, 4 

## Ашиглах сангуудыг зарлах

## Cell 3

```python
# Pip алдааг үл тоомсорлох

import cv2 
import math
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve2d as conv2d
import scipy.sparse as sps
from PIL import Image

import sparseqr
```

## Cell 4

```python


# зураг унших
img = cv2.imread("img2.png")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

h, w = img.shape[:2]

# center crop
x1 = int(w * 0.2)
x2 = int(w * 0.8)
y1 = int(h * 0.2)
y2 = int(h * 0.8)

cropped = img[y1:y2, x1:x2]

# resize хийж буцааж анхны хэмжээ рүү томруулах
ortho_like = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_CUBIC)

# харуулах
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(img)
plt.title("Perspective Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(ortho_like)
plt.title("Orthographic-like Image")
plt.axis("off")

plt.tight_layout()
plt.show()
```

## Cell 5

```python


img = cv2.imread("img1.png")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

h, w = img.shape[:2]

src = np.float32([
    [0,0],
    [w,0],
    [w,h],
    [0,h]
])

dst = np.float32([
    [50,0],
    [w-50,30],
    [w-20,h],
    [30,h]
])

M = cv2.getPerspectiveTransform(src, dst)

warped = cv2.warpPerspective(img, M, (w,h))

plt.subplot(1,2,1)
plt.imshow(img)
plt.title("Original")

plt.subplot(1,2,2)
plt.imshow(warped)
plt.title("Perspective Warp")

plt.show()
```

## 1. Sparse Матрицыг тодорхойлох

## Cell 7

```python
def sparseMatrix(i, j, Aij, imsize):
    """ 2D шугаман хөршийн операторуудыг агуулсан sparse матриц бүтээх
    Оролт:
        Aij = [ni, nj, nc] nc: хязгаарлагдсан хөршийн тоо
        i: мөрийн индекс
        j: баганы индекс
        imsize: [nrows ncols]
    Буцаана:
        A: sparse матриц. Мөр бүрт нэг 2D шугаман оператор
    """
    ni, nj, nc = Aij.shape
    nij = ni*nj
    
    a = np.zeros((nc*nij))
    m = np.zeros((nc*nij))
    n = np.zeros((nc*nij))
    grid_range = np.arange(-(ni-1)/2, 1+(ni-1)/2)
    jj, ii = np.meshgrid(grid_range, grid_range)
    ii = ii.reshape(-1,order='F')
    jj = jj.reshape(-1,order='F')
    
    
    k = 0
    for c in range(nc):
        # матрицийн индексийг авах
        x = (i[c]+ii) + (j[c]+jj)*nrows
        a[k:k+nij] = Aij[:,:,c].reshape(-1,order='F')
        m[k:k+nij] = c
        n[k:k+nij] = x
        
        k += nij
    
    m = m.astype(np.int32)
    n = n.astype(np.int32)
    A = sps.csr_matrix((a, (m,  n)))
    
    return A
```

## 2. Дэлхийн параметрүүдийг тодорхойлж, ирмэгийг нь дүрслэх

## Cell 9

```python
# Дэлхийн параметрүүд
theta = 30*math.pi/180

img = cv2.imread('img4.png')
img = img[:, :, ::-1].astype(np.float32)

nrows, ncols, colors = img.shape
ground = (np.min(img, axis=2) > 110).astype(np.float32)
print('ground', ground.shape, ground)
foreground = (ground == 0).astype(np.float32)

m = np.mean(img, 2)
kern = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
dmdx = conv2d(m, kern, 'same')
dmdy = conv2d(m, kern.transpose(), 'same')

mag = np.sqrt(dmdx**2 + dmdy**2)
mag[0, :] = 0
mag[-1, :] = 0
mag[:, 0] = 0
mag[:, -1] = 0

edge_orientation = np.arctan2(dmdx, dmdy)
edges = mag >= 30
edges = edges * foreground

## Хаалт болон холбоотой ирмэг
pi = math.pi
vertical_edges = edges*((edge_orientation<115*pi/180)*(edge_orientation>65*pi/180)+(edge_orientation<-65*pi/180)*(edge_orientation>-115*pi/180));
horizontal_edges = edges * (1-vertical_edges) 

kern = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
horizontal_ground_to_foreground_edges = (conv2d(ground, kern, 'same'))>0;
horizontal_foreground_to_ground_edges = (conv2d(foreground, kern, 'same'))>0;
vertical_ground_to_foreground_edges = vertical_edges*np.abs(conv2d(ground, kern.transpose(), 'same'))>0


occlusion_edges = edges*(vertical_ground_to_foreground_edges + horizontal_ground_to_foreground_edges)
contact_edges   = horizontal_edges*(horizontal_foreground_to_ground_edges);


E = np.concatenate([vertical_edges[:,:,None], 
                    horizontal_edges[:,:,None], 
                    np.zeros(occlusion_edges.shape)[:,:,None]], 2)


# Дүрслэх
plt.figure()
plt.subplot(2,2,1)
plt.imshow(img.astype(np.uint8))
plt.axis('off')
plt.title('Input image')
plt.subplot(2,2,2)
plt.imshow(edges == 0, cmap='gray')
plt.axis('off')
plt.title('Edges')

# Хэвүүд
K = 3
ey, ex = np.where(edges[::K, ::K])
ex *= K
ey *= K
plt.figure()
plt.subplot(2,2,3)
plt.imshow(np.max(mag)-mag, cmap='gray')
dxe = dmdx[::K, ::K][edges[::K, ::K] > 0]
dye = dmdy[::K, ::K][edges[::K, ::K] > 0]
n = np.sqrt(dxe**2 + dye**2)
dxe = dxe/n
dye = dye/n
plt.quiver(ex, ey, dxe, -dye, color='r')
plt.axis('off')
plt.title('Normals')


plt.subplot(2,2,4)
plt.imshow(np.max(mag)-mag, cmap='gray')
# sin болон cos ашиглан хэв-ийн дүрслэлийг дахин дүрслэх
# Тайлбар: -dye_mod энд баруун дээд булан байгаа учраас plot-д ашигласан
dxe_mod = nx = np.sin(edge_orientation[::K, ::K][edges[::K, ::K] > 0])
dye_mod = ny = np.cos(edge_orientation[::K, ::K][edges[::K, ::K] > 0])
plt.quiver(ex, ey, dxe_mod, -dye_mod, color='r') # at ex, ey location, plot dx, -dy
plt.axis('off')
plt.title('Recreated Normals')
plt.show()


# Ирмэг, хил хязгаар
plt.figure()
plt.subplot(2,2,1)
plt.imshow(img.astype(np.uint8))
plt.axis('off')
plt.title('Input image')


plt.subplot(2,2,2)
plt.imshow(E+(edges == 0)[:, :, None])
plt.axis('off')
plt.title('Edges')


plt.subplot(2,2,3)
plt.imshow(1-(occlusion_edges>0), cmap='gray')
plt.axis('off')
plt.title('Occlusion boundaries')

plt.subplot(2,2,4)
plt.imshow(1-contact_edges, cmap='gray')
plt.axis('off')
plt.title('Contact boundaries');
```

## TODO: Ирмэгийн хувьсагчдыг үүсгэх (Асуудал 4 & 5)

## Cell 11

```python
Nconstraints = nrows*ncols*20
Aij = np.zeros((3, 3, Nconstraints))
b = np.zeros((Nconstraints, 1))

# Индекс, тоолуур
ii = np.zeros((Nconstraints, 1))
jj = np.zeros((Nconstraints, 1))
global c
c = 0

# Эдгээр нь үргэлж одоогийн индексээр шинэчлэгдэнэ
def update_indices():
  global c
  ii[c] = i
  jj[c] = j
  c += 1

# Шугаман хаалт бүтээх
for i in range(1, nrows-1):
  for j in range(1, ncols-1):
    # Y = 0
    if ground[i,j]:
      Aij[:,:,c] = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]])
      b[c]       = 0
      update_indices()
    else:
      # Одоогийн хөрш захад хүрсэн эсэхийг шалга
      edgesum = np.sum(edges[i-1:i+2,j-1:j+2])
      # Одоогийн хөрш газрын пикселд хүрсэн эсэхийг шалгаарай
      groundsum = np.sum(ground[i-1:i+2,j-1:j+2])
      # Одоогийн хөрш босоо пикселд хүрсэн эсэхийг шалгана уу
      verticalsum = np.sum(vertical_edges[i-1:i+2,j-1:j+2])
      # Одоогийн хөрш хөндлөн пикселд хүрсэн эсэхийг шалгаарай
      horizontalsum = np.sum(horizontal_edges[i-1:i+2,j-1:j+2])

      # TODO: ирмэгийн чиглэл (одоогийн хөрш зэргэлдээ ирмэгийн пикселийн дундаж) 
      # үүсгэж Aij, ii, jj, b, c ашиглан theta, edge_orientation, болон бичил сегментэд гаргаж авсан constraint/transform матриц
    
      #####################################################
      ### ДООРХ КОДЫГ (TODOS) ГҮЙЦЭЭЖ ТАЙЛАНДАА ОРУУЛАХ ###
      #####################################################
      
      # Холбох ирмэг: Y = 0
      # Шаардлагатай: хувиргах матриц
      # TODO: Кодыг гүйцээх

      kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
      ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
      kxx = np.array([[0, 0, 0], [1, -2, 1], [0, 0, 0]], dtype=np.float32)
      kyy = np.array([[0, 1, 0], [0, -2, 0], [0, 1, 0]], dtype=np.float32)
      kxy = 0.25*np.array([[1, 0, -1], [0, 0, 0], [-1, 0, 1]], dtype=np.float32)

      if edgesum > 0:
        edge_mask = edges[i-1:i+2, j-1:j+2] > 0
        local_ori = edge_orientation[i-1:i+2, j-1:j+2][edge_mask]
        edge_orientation_local = np.arctan2(np.mean(np.sin(local_ori)), np.mean(np.cos(local_ori)))
      else:
        edge_orientation_local = edge_orientation[i, j]

      if contact_edges[i, j]:
        Aij[:,:,c] = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]])
        b[c]= 0
        update_indices()
      
      # Босоо ирмэг: dY/dy = 1/cos(theta)
      # Шаардлагатай: хувиргах матриц, theta 
      # 1/8 нь хэвийн болгох
      # TODO: Кодыг гүйцээх
      if verticalsum > 0 and groundsum == 0:
        Aij[:,:,c] = (1.0/8.0)*ky
        b[c]       = 1.0/np.cos(theta)
        update_indices()
      
      # Хэвтээ ирмэг: dY/dt = 0 
      # Тайлбар: бусад хувьсагчийг ашиглан t илэрхийлэх хэрэгтэй болно
      # Шаардлагатай: хувиргах матриц, i, j, edge_orientation
      # TODO: Кодыг гүйцээх
      if horizontalsum > 0 and groundsum == 0 and verticalsum == 0:
        Aij[:,:,c] =  (np.cos(edge_orientation_local)*kx - np.sin(edge_orientation_local)*ky)/8.0
        b[c]       = 0
        update_indices()

      # Хоёр дугаар эрэмбийн уламжлал = 0 (0.1-ээр жин нь хязгаарлагдмал чадлыг бууруулах)
      # Шаардлагатай: олон хувиргах матриц
      # TODO: Кодыг гүйцээх
      if groundsum == 0:
        Aij[:,:,c] = 0.1*kxx
        b[c]       = 0
        update_indices()
        
        Aij[:,:,c] = 0.1*kyy
        b[c]       = 0
        update_indices()

        Aij[:,:,c] = 0.1*kxy
        b[c]       = 0
        update_indices()

      ################################################################
      ###################### ЭНДЭЭС ДУУСНА ###########################
      ################################################################

# Хязгаарлалтын шийдэл
ii = ii[:c]
jj = jj[:c]
Aij = Aij[:,:,:c]
b = b[:c]
A = sparseMatrix(ii, jj, Aij, nrows)
Y = sparseqr.solve( A, b)

# Векторыг дүрс болгон хувиргах
Y = np.reshape(Y, [nrows, ncols], order='F')

# 3D дэлхийн координатууд бүтээх
x, y = np.meshgrid(np.arange(ncols), np.arange(nrows))
x = x.astype(np.float32)
y = y.astype(np.float32)
x -= nrows/2
y -= ncols/2

# Эцсийн координатууд
X = x
Z = Y*np.cos(theta)/np.sin(theta) - y/np.sin(theta)
Y = -Y
Y = np.maximum(Y, 0);

E = occlusion_edges.astype(np.float32);
E[E > 0] = np.nan;
Z = Z+E; #  Хязгаарлагдсан ирмэгүүдийг арилгах

# Шийдлийг харуулах
plt.figure()
plt.subplot(2,2,1)
plt.imshow(img[1:-1, 1:-1].astype(np.uint8))
plt.axis('off')
plt.title('Edges')

plt.subplot(2,2,2)
plt.imshow(Z[1:-1, 1:-1], cmap='gray')
plt.axis('off')
plt.title('Z')


plt.subplot(2,2,3)
plt.imshow(Y[1:-1, 1:-1], cmap='gray', vmin=0, vmax=175)
plt.axis('off')
plt.title('Y')

plt.subplot(2,2,4)
plt.imshow(X[1:-1, 1:-1], cmap='gray')
plt.axis('off')
plt.title('X')

# 3D Проекц
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.set_zlim(0, 175)

# TODO Асуудал 5 
# Өгөгдсөн зурагнуудаас дор хаяж хоёр дахин, зураг бүрт наад зах нь хоёр өөр харах өнцгөөр бичлэгийг дахин гүйлгэ. 
# Үүсгэсэн төлөвлөгөөнүүдээ тайландаа оруул (5-р асуудал). Бидний үр дүн нь сайн биш байхыг анхаараарай. 
# 6-р асуудалд хариулахдаа энэ аргын гаргадаг хүчтэй таамаглалуудын талаар бод. Бид дараа нь ижил төстэй асуудлуудын илүү хүчирхэг аргуудыг олж харах болно 

# Харахыг хүссэн өнцгийг энд оруул
ax.view_init(20, -120)
ax.plot_surface(X,Z,Y, facecolors=img/255., shade=False)
```

### Шийдэл
Цагаан дэвсгэр дээр гарах ёстой (Z дээрх тойм нь ил тод гэдгийг анхаар)

**Шийдлийг хуулж илгээх нь оноонд тооцогдохгүй болно.**

## Cell 13

```python
plt.imshow(cv2.cvtColor(cv2.imread('pset_1_reference.png'), cv2.COLOR_BGR2RGB))
plt.show()
```

