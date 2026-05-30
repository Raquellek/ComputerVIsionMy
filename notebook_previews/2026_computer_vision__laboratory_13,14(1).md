# 2026_computer_vision/laboratory_13,14(1).ipynb

Source notebook: [`2026_computer_vision/laboratory_13,14(1).ipynb`](../2026_computer_vision/laboratory_13,14(1).ipynb)

# Асуудал 1: 3D Projective Geometry and Structured Light

Энэ даалгавар нь Google Colab дээр зохион байгуулсан энэ Jupyter notebook дотор бүрэн агуулагдсан байдаг. Ингэснээр орчны ямар ч зохион байгуулалт хэрэггүй. Хэрэв та өөрийн dev орчинд илүү тухтай байгаа бол оронд нь энэ notebook чөлөөтэй татаж авах ("Файл -> Татаж авах -> татаж авах .ipynb") болон өөрийн docker орчинд засварлах. Google-ийн данс руу орж "Файл -> Драйв дахь хуулбарыг хадгалах" гэсэн дарна уу. Дараа нь notrbook хянан засварлаж, даалгавраа хийж дуусгана.

## 0.1. Imports

## Cell 3

```python
# Install openmesh
!pip install openmesh

# Visualization libraries
import tqdm
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import animation, rc

%matplotlib inline
%config InlineBackend.figure_format='retina'

import numpy as np
import torch


from typing import Callable, List, Optional, Tuple, Any, Iterable


from collections import namedtuple

torch.manual_seed(1234)
np.random.seed(1234)
```

## 0.2. Utilities

## Cell 5

```python
# Энэ асуудалд CUDA төхөөрөмж шаардахгүй. Зөвхөн CPU ашиглан хийж болно
device = torch.device("cpu")


# Асуудал (Structured Light)
#
Scene = namedtuple('Scene',
                   ['rgb_ground_truth',
                    'z_proj_ground_truth',
                    'z_cam_ground_truth',
                    'cam_extrinsics',
                    'cam_intrinsics',
                    'proj_extrinsics',
                    'proj_intrinsics'])
```

## Cell 6

```python
# Дүрслэх функцүүд
def imshow(img, ax=plt, cmap=None):
    if len(img.shape) == 3:
        # өнгөт зураг
        img_RGB = img[:,:,::-1] # BGR-аас RGB руу хөрвүүлэх
        img_RGB[np.isnan(img_RGB)] = img_RGB[~np.isnan(img_RGB)].min()
        axis_image = ax.imshow(img_RGB, cmap=cmap)
    else:
        # Гүн зураг
        img_depth = img.copy()
        img_depth[np.isnan(img_depth)] = img_depth[~np.isnan(img_depth)].min() # visualize nan as the minimal depth
        axis_image = ax.imshow(img_depth, cmap=cmap)

    return axis_image

# Анимэйшн цуврал кадруудыг үзүүлэхэд хялбар болгох
class AnimationWrapper():
    def __init__(self, rows, cols, frames, figsize=(8, 6)):
        self.rows, self.cols = rows, cols
        self.frames = frames

        self.fig = plt.figure(figsize=figsize)
        self.axes = []
        self.axis_images = []
        self.data = []
        self.pbar = None
        for r in range(rows):
            for c in range(cols):
                ax = plt.subplot(rows, cols, r * cols + c + 1)
                img = imshow(frames[0][r * cols + c], ax=ax)

                self.axes.append(ax)
                self.axis_images.append(img)
                self.data.append([])
        plt.close()

        # Дээд хязгаарыг 100 MB хүртэл тогтоох, default нь 20 MB

        matplotlib.rcParams['animation.embed_limit'] = 100

    def get_axes(self):
        return self.axes

    def animate(self, i):
        self.pbar.update(1)

        for ax_id in range(len(self.axis_images)):
            frame = self.frames[i][ax_id]
            if len(frame.shape) == 3:
                self.axis_images[ax_id].set_data(frame[:,:,::-1])
            else:
                depth = frame.copy()
                depth[np.isnan(depth)] = depth[~np.isnan(depth)].min()
                self.axis_images[ax_id].set_data(depth)
                self.axis_images[ax_id].set_clim(depth.min(), depth.max())
        return tuple(self.axis_images)

    def generate(self):
        self.pbar = tqdm.tqdm(total = len(self.frames), position=0, leave=True, desc="Building animation... ")
        self.anim = animation.FuncAnimation(self.fig, self.animate, frames=len(self.frames), interval=100, blit=True)

        rc('animation', html='jshtml')
```

## 0.3. Кодоо шалгах


Шалгах үйлдлийг хялбарчлахын тулд  "**check_function**" хэмээх тестийн функцийг бичсэн. Энэ нь таныг on_ дүн авах _every функцийн unit-test бүрд ажиллана. Энэ нь үйл ажиллагаа ямар нэг ухаалаг зүйл хийж байгаа эсэхийг энгийн, гүехэн шалгах боломжийг олгоно.

Хэрэв бүх функц энэ шалгалтыг давсан тохиолдолд бүрэн оноо авах болно гэдгийг анхаарна уу **not guaranteed** юм. Манай дүнгийн скриптэд бид таны функцийг илүү нарийн шалгадаг.

## Cell 8

```python
def check_function(test_name, function_name, test_input, test_output):
    try:
        student_output = function_name(*test_input)
    except TypeError as error:
        print("\033[31m ", "Function ", test_name, " has a error and didn`t run cleanly. Error:", error, " \033[0m")
        return False
    except NotImplementedError as error:
        print("\033[31m ", "Function ", test_name, " has not been implemented. Remember to remove the NotImplementedError statement after you implement a method", " \033[0m")
        return False
    if isinstance(student_output, tuple):
        student_output = list(student_output)
    else:
        student_output = [student_output]
    for i in range(len(test_output)):
        if not torch.allclose(student_output[i], test_output[i], rtol=1e-03, atol=1e-05):
            print("\033[31m ", test_name, ": Your function DOES NOT work.", " \033[0m")
            return False
    print("\033[32m ", test_name, ": Your function works!", " \033[0m")
    return True
```

# 1. 3D Transformations & Projective Geometry
Бид 3D орон зайд цэгүүд дээр зарим энгийн хувиргалтуудыг бичиж, тэдгээрийг 2D зургийн зай руу хэрхэн төсөөлөхийг сурч, энгийн цэгийн үүлийг индүүдэхийн тулд хэрэгжүүлэхээс эхэлнэ.

## 1.1. Rigid-body transforms

**Эхний даалгавар** гэдэг нь өгөгдсөн 3D цэгт *rigid-body хувиргах* гэсэн функцийг бичих юм. Өөрөөр хэлбэл, ээлжит болон орчуулга.
Ялангуяа бид байнга хэрэг болох мэс заслуудыг хэрэгжүүлнэ. Үүнд: *камерын координатаас* цэгийг *дэлхийн координат* болгон хувиргах, эсрэгээр нь. Эхлээд, хатуу биеийн хувиралтын талаар ярилцъя.


Бидний өөрчлөхийг хүсч буй $\mathbf{v}$ векторыг авч үзвэл, хатуу биетийн хувиргах нь дараах байдлаар тодорхойлогдоно:

$$
\mathbf{v}` = \mathbf{R} \mathbf{v} + \mathbf{t},
$$
Эргүүлэх матрицтай $\mathbf{R} \in SO(3)$, орчуулгатай $\mathbf{t} \in \mathbb{R}^3$.


Энэ хувиргалтыг матриц-вектор үржвэр, нийлбэр болгон хуваахын оронд *homogeneous координат*-аар ажиллуулж болно. Ижил төстэй координатуудад бид зүгээр л $\mathbb{R}^3$ дахь векторууд болон цэгүүдийг дөрөв дэх координатаар сунгадаг. _Points_ нь 1-ээр сунгагддаг. Учир нь орчуулга нь тэдгээрийг үр дүнтэй болгох ёстой. _Чиглүүллэг_ орчуулга үр дүнд хүргэх ёсгүй тул 0-ээр сунгана.


Өөрөөр хэлбэл, pointcloud дэх бүх цэгүүдэд бид дөрөв дэх координат болох 1-ийг бүгдэд нь зүгээр л хавсаргадаг

Энэ нь дараах хэлбэрийн ганц матриц болгон бүрэн хувиргалтыг компактаар төлөөлөх боломжийг бидэнд олгодог. Үүнд:
$$
    \mathbf{T} = \begin{bmatrix}
                    \mathbf{R} & \mathbf{t} \\
                    \mathbf{0} & 1
                 \end{bmatrix}
$$
Дараа нь бид нэг матриц-вектор бүтээгдэхүүн болгон rigid-body хувиргалтыг дараах байдлаар бичиж болно:

$$
\mathbf{v}` = \mathbf{T} \mathbf{v}
$$
$\mathbf{v}$ нь 1 гэсэн дөрөв дэх бүрэлдэхүүн хэсэгтэй тул $\mathbf{v}$ -ийн эхний гурван бүрэлдэхүүн хэсэг нь ээлжлэн, 4-р компонент нь $\mathbf{T}$ орчуулгын хэсгийг нэмж үр дүнд нь хүргэдэг.


Энэ нь бас нэг perk байна. Хэрэв бид энэ хувиргалтыг буцаахыг хүсвэл матриц $\mathbf{T}$, өөрөөр хэлбэл:

$$
    \mathbf{v} = \mathbf{T}^{-1} \mathbf{v}.
$$
Доор 3 функцийг хэрэгжүүлээрэй. Нэг нь *points* (1-ийг координатуудад хавсаргах), нэг нь *vectors* (0-ийг координатуудад хавсаргах), нэг нь ижил төстэй цэгүүд / векторуудад rigid-body хувиралыг хэрэгжүүлэх.

## Cell 11

```python
def homogenize_points(points: torch.Tensor) -> torch.Tensor:
    """"1" -ийг хэмжээст DIM-ийн (багц) цэгүүдийн координатуудад хавсаргана.


    Args:
        points: points of shape (N, DIM)

    Returns:
        points_hom: points with appended "1" dimension of shape (N, DIM + 1)
    """

    # Кодоо энд бичээд доорх босго командыг хасна уу.
    ones = torch.ones(*points.shape[:-1], 1, dtype=points.dtype, device=points.device)
    points_hom = torch.cat([points, ones], dim=-1)
    return points_hom

# "Кодоо шалгах" хэрэв алдсан бол!

# Энэ функц нь 0.5 оноотой.

check_function("homogenize_points",
               homogenize_points,
               [torch.tensor([[0., 0., 0.]])],
               [torch.tensor([[0., 0., 0., 1.]])])
```

## Cell 12

```python
def homogenize_vecs(vectors: torch.Tensor) -> torch.Tensor:
    """DIM-ийн хэмжээсийн (багц) векторуудын координатуудад "0" гэж хавсаргана.


    Args:
        vectors: vectors of shape (..., DIM)

    Returns:
        vectors_hom: vectors with appended "0" dimension of shape (N, DIM + 1)
    """

    # Кодоо энд бичээд доорх босго командыг хасна уу.
    zeros = torch.zeros(*vectors.shape[:-1], 1, dtype=vectors.dtype, device=vectors.device)
    vectors_hom = torch.cat([vectors, zeros], dim=-1)
    return vectors_hom


# Энэ функц нь 0.5 оноотой.
check_function("homogenize_vecs",
               homogenize_vecs,
               [torch.zeros(1, 4)],
               [torch.tensor([[0., 0., 0., 0., 0.]])])
```

## Cell 13

```python
def transform_rigid(xyz_hom: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
    """rigid-body хувирлыг (багц) цэг / векторт хэрэгжүүлэх.


    Args:
        xyz_hom: homogenized 3D points of shape (N, 4)
        T: rigid-body transform matrix of shape (4, 4)

    Returns:
        xyz_trans_hom: transformed points *in homogeneous coordinates*.
    """


    # Кодоо энд бичээд доорх босго командыг хасна уу.
    # xyz_hom: (N, 4), T: (4, 4)
    # T @ each column → transpose trick
    xyz_trans_hom = (T @ xyz_hom.T).T
    return xyz_trans_hom
# Энэ функц нь 1 оноотой.
check_function("transform_rigid",
               transform_rigid,
               [torch.tensor([[0., 0, 0, 1]]),
                torch.tensor([[0, 0, 0, 1.],
                              [0, 0, 0, 0],
                              [0, 0, 0, 0],
                              [0, 0, 0, 1]])],
               [torch.tensor([[1., 0, 0, 1.]])])
```

## 1.2. Camera parameters and transforms

Сургалтын явцад ярилцсаны дагуу камер нь өгөгдсөн 3D зургийг (бидний pointcloud гэх мэт) ойлгож байгаа зургийг загварчилахын тулд бид pinhole камерыг extrinsic (гаднах) камерын матриц, intrinsic (доторх) камерын матриц гэсэн хоёр параметрээр загварчилдаг.


### 1.2. (a) Camera Extrinsics
Extrinsic камерын матриц нь rigid-body хувиргах нь "хаана" камер нь зарим дэлхийн гарал үүсэлтэй харьцуулахад тодорхойлдог. Бид энэ камерыг үргэлж ``cam2world`` форматаар хадгалах болно. Өөрөөр хэлбэл, камерын координатаар тодорхойлогдсон цэгийг дэлхийн координатууд руу аваачдаг rigid-body хувиргалт юм. ``cam2world`` ба ``world2cam`` хувирлууд нь бие биенийхээ урвуу байдаг


Бүх курсын хувьд бид камерын координатуудад зориулсан **OpenCV конвенц**-ийг үргэлж боддог. Энэ нь:


*   Зургийн гарал үүсэл $(0, 0)$ нь зүүн дээд буланд
*   y-axis points down
*   x-axis points right
*   z-axis points _into зураг plane_, өөрөөр хэлбэл камерын өмнө байгаа бүх зүйл эерэг z утга (гүн) байдаг.


Дараа нь бид камераас дэлхийн координат, эсрэгээр цэг, векторуудыг хувиргах тав тухтай функцуудыг бичнэ.

Доор **`transform_world2cam`, `transform_cam2world`** функцуудыг ижил төстэй 3D цэг/вектороор дуудах, дараа бүх функцүүд ``cam2world`` матрицаар дуудагдана гэж үргэлж бодох болно.  World2cam болон cam2world-ийн rigid-body хувирлууд нь бие биенийхээ эсрэг байдаг гэдгийг хэрэглээрэй. Мөн дээр бичсэн rigid-body-тэй хувиргах функцийг ашигла



Камерын матрицуудыг илүү сайн ойлгохын тулд энэ сэдвээр энэхүү [3 хэсэг блог](https://ksimek.github.io/2012/08/14/decompose/) уншихыг санал болгож байна

## Cell 16

```python
def transform_world2cam(xyz_world_hom: torch.Tensor, cam2world: torch.Tensor) -> torch.Tensor:
    """3D ертөнцийн координатуудаас цэгүүдийг 3D камерын координат болгон хувиргадаг.


    Args:
        xyz_world_hom: homogenized 3D points of shape (N, 4)
        cam2world: camera pose of shape (4, 4)

    Returns:
        xyz_cam_hom: points in homogeneous camera coordinates (N, 4)
    """

    # Кодоо энд бичээд доорх босго командыг хасна уу.
    world2cam = torch.inverse(cam2world)
    xyz_cam_hom = transform_rigid(xyz_world_hom, world2cam)
    return xyz_cam_hom

# Энэ функц нь 1 оноотой.
check_function("transform_world2cam",
               transform_world2cam,
               [torch.tensor([[0., 0., 0., 1.]]),
                torch.tensor([[1., 0., 0., 0.],
                            [0., 1., 0., 5.],
                            [0., 0., 1., 0.],
                            [0., 0., 0., 1.]])],
               [torch.tensor([[0., -5., 0., 1]])])
```

## Cell 17

```python
def transform_cam2world(xyz_cam_hom: torch.Tensor, cam2world: torch.Tensor) -> torch.Tensor:
    """3D камерын координатаас цэгүүдийг 3D ертөнцийн координат болгон хувиргадаг.


    Args:
        xyz_cam_hom: homogenized 3D points of shape (N, 4)
        cam2world: camera pose of shape (4, 4)

    Returns:
        xyz_world: points in homogeneous world coordinates (N, 4)
    """

    # Кодоо энд бичээд доорх босго командыг хасна уу.
    xyz_world_hom = transform_rigid(xyz_cam_hom, cam2world)
    return xyz_world_hom

# Энэ функц нь 1 оноотой.
check_function("transform_cam2world",
               transform_cam2world,
               [torch.tensor([[0., 0., 0., 1.]]),
                torch.tensor([[1., 0., 0., 0.],
                            [0., 1., 0., 5.],
                            [0., 0., 1., 0.],
                            [0., 0., 0., 1.]])],
               [torch.tensor([[0., 5., 0., 1]])])
```

### 1.2. (b) Camera Intrinsics

Дараа нь бид **intrinsic камерын параметрүүд**-ыг харах болно. Лекц дээр ярилцсаны дагуу эдгээр нь проектион мэдээллийн параметрүүдийг хадгалдаг. Өөрөөр хэлбэл, энэ нь 3D камерын координатаас тухайн цэгийн координатуудыг камерын зургийн онгоц дээр, өөрөөр хэлбэл пикселийн координатуудыг авдаг газрын зураг юм.


Pinhole камерын хувьд intrinsic камер матриц нь хэлбэр

$$
\mathbf{K}_{cv} = \begin{bmatrix}
                f_x & 0 & c_x \\
                0 & f_y & c_y \\
                0 & 0 & 1 \\
             \end{bmatrix}
$$

$f_x$, $f_y$ -ийн өргөн, өндрийн хувьд фокул урттай, $c_x$ болон $c_y$ $x$, $y$ пикселийн координатуудтай.

Лекцийн дараа доор камерын координатуудад ижил төстэй 3D цэг, мөн камерын интринсикийг авч, пикселийн координат дахь ижил төстэй цэгүүдийг буцааж өгөхийн тулд зургийн хавтгай тэдгээрийг төсөөлдөг функц "project"-ийг хэрэгжүүлээрэй.

## Cell 19

```python
def project(xyz_cam_hom: torch.Tensor, intrinsics: torch.Tensor) -> torch.Tensor:
    """Төслүүдийн ижил төстэй 3D цэгүүдийг камерын координатуудад xyz_cam_hom пикселийн координатуудад ижилсүүлсэн.


    Args:
        xyz_cam_hom: 3D points of shape (N, 4)
        intrinsics: camera intrinsics of shape (3, 3)

    Returns:
        uv_hom: homogeneous pixel coordinates of shape (N, 3) (final coordinate is 1)
    """

    # Кодоо энд бичээд доорх босго командыг хасна уу.
    # xyz_cam_hom: (N,4) → drop homogeneous dim → (N,3)
    xyz = xyz_cam_hom[:, :3]

    # K @ xyzᵀ → (3,N), тэгш хэмийг авна → (N,3)
    uv = (intrinsics @ xyz.T).T

    # z-д хуваах: (u/z, v/z, 1)
    uv_hom = uv / uv[:, 2:3]
    return uv_hom

# Энэ функц нь 2 оноотой.
check_function("project", project,
               [torch.tensor([[0., 0., 5, 1]]),
                torch.tensor([[32., 0, 64],
                              [0,  32, 64],
                              [0,   0,  1]])],
               [torch.tensor([[64., 64., 1.]])])
```

## 1.3. Transforming and Rendering Mesh Vertices

### Downloading the Bunny Mesh
**Энэ дэд хэсэгт хийх зүйл байхгүй, зүгээр л уншиж, өгөгдсөн эсийг ажиллуулах хэрэгтэй**

Бид Грег Туркын 1993 оны [алдарт "Stanford bunny"](https://faculty.cc.gatech.edu/~turk/bunny/bunny.html)-ийн 3D сканыг таны бичих кодыг тестийн самбар болгон ашиглах болно. Энэ эхний хэсэгт бид зөвхөн цэгийн үүлийг бүрдүүлдэг мэсний vertices-ийг ашиглах болно.


Бид mesh [alecjacobson](http://www.cs.toronto.edu/~jacobson/)`-ийн [`common-3d-test-models``(https://github.com/alecjacobson/common-3d-test-models) татаж авна.

## Cell 22

```python
url = "https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/stanford-bunny.obj"
!wget --quiet --show-progress --no-clobber {url}
!ls -l stanford-bunny.obj
```


Бид mesh-ийг ачаалахын тулд `pytorch3d` ашигладаг. Энэ нь `.get_mesh_verts_faces()` гэж дуудан ургийнх нь авах боломжийг олгодог

## Cell 24

```python
import openmesh
bunny_mesh = openmesh.read_trimesh('stanford-bunny.obj')
verts = torch.tensor(bunny_mesh.points(), dtype=torch.float)
verts = verts - verts.mean(dim=0)
verts = verts / verts.max()
verts = verts * 1.4
```

Энд зургийн орон зайд 2D цэгүүдийн тархсан хэсгийг төлөвлөх matplotlib туслагч функцийг харуулав.

## Cell 26

```python
def plot_image_space_points(
    vertices,
    alpha=.5,
    title=None,
    max_points=10_000,
    xlim=(-1, 1),
    ylim=(-1, 1)):

    vertices = vertices.cpu()

    assert len(vertices.shape) == 2
    N, dim = vertices.shape
    assert dim==2

    if N > max_points:
        vertices = np.random.default_rng().choice(vertices, max_points, replace=False)

    fig = plt.figure(figsize=(6,6))

    ax = fig.add_subplot(111)

    ax.set_xlabel("x")
    ax.set_ylabel("y")

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    # ax.set_axis_off()

    ax.scatter(*vertices.T, alpha=alpha, marker=',', lw=.5, s=1, color='black')
    plt.show(fig)
```

### 1.3. (a) Simple point cloud renderer
Энгийн point cloud рендерийг бий болгохын тулд бүх зүйлийг нэгтгэх цаг!

Нэгдүгээрт, туршилтын камерыг тодорхойлъё. Бид камерын pose, `cam2world`, болон intrinsics параметрүүдийг тодорхойлох хэрэгтэй болно, `K`.

Доор `cam2world` матриц болон intrisics матриц `K` гэж заасан. Ийм байдлаар:


#### Camera pose specifications:
* Камерын төв дээр $O = (x_o, y_o, z_o) = (0, 0, 3)$.
* Камерын эргэлт нь хэрэв банниг орчуулбал "Right side up", өөрөөр хэлбэл урд талын үзэмжээр гэсэн утгатай болно. Сануулга: Bunny онгоцны parralel дээр XZ онгоц руу "зогсож" байна. Bunny-ийн "Up" нь эерэг Y-тэнхлэгт байна. Энэ мэдээлэл болон 1.2-оос OpenCV-ийн тодорхойлолтын мэдлэгтэй болно. (a), cam2world матрицын ээлжийн матриц хэсгийг олж болно.


#### Camera intrinsics specifications:
* Зураг нь 1-ийн хажуу тал, пикселийн төв 0.5-тай байх ёстой.
* Харах талбар нь 90 градус байх ёстой
* Дараа нь тэгшитгэлээр дамжуулан фоккал уртыг олж болно
$$\text{tan}(0.5*\text{FOV}) = (0.5 * \text{imagesize}) / (\text{focallength})$$

## Cell 28

```python
img_resolution = (256, 256)

test_cam2world = torch.tensor([[1., 0., 0., 0.],
                               [0., -1., 0., 0.],
                               [0., 0., -1., 3.],
                               [0., 0., 0., 1.]], device=device)
test_K  = torch.tensor([[0.5, 0., 0.5],
                        [0., 0.5, 0.5],
                        [0., 0.,  1.]], device=device)
```


Одоо бид камерын зургийн plane дээрх цэгүүдийг төсөөлж, үүний тархсан хэсгийг хийх болно!

## Cell 30

```python
v_hom = homogenize_points(verts)
xyz_cam_hom = transform_world2cam(v_hom, test_cam2world)
xy_pix_hom = project(xyz_cam_hom, test_K)

plot_image_space_points(xy_pix_hom[..., :2], xlim=(0, 1), ylim=(0, 1))
```

Бид хэд хэдэн зүйлийг ажиглаж байна:

1. bunny толгой дээрээ байна.
2. Энэ нь проекцлогдсон цэгүүдийн *байнгын координат* -ын тархалтын хэсэг бол зураг нь ихэвчлэн пикселийн сүлжээнд задарч байдаг.
3. Энэ пляцийн $(0, 0)$-ийн гарал үүсэл нь _bottom left_ байгааг анхаарна уу! Энэ нь бидний таамаглаж байсан OpenCV камерын координатын системээс өөр юм. Гарал үүсэл нь _top left_!

Бид эдгээр цэгүүдэд хандах функц, **"discretize_normalized_2d_pointclouid_to_img"**-ийг өгсөн. **Та өөрчлөх шаардлагагүй, зүгээр л өөрийн цэг үүлний тархай бутархайг харуулахын тулд ашиглах хэрэгтэй.**

## Cell 32

```python
def discretize_normalized_2d_pointcloud_to_img(
    pointcloud_2d,
    img_resolution = (100, 100)
):
    img = np.zeros(img_resolution)
    x, y = np.split(pointcloud_2d, 2, axis=-1)
    x *= img_resolution[0]
    y *= img_resolution[1]

    x, y = x.int(), y.int()
    img[y, x] = 1.

    return img

img = discretize_normalized_2d_pointcloud_to_img(xy_pix_hom.cpu()[..., :2],
                                          img_resolution=img_resolution)

plt.figure(figsize=(10, 10))
plt.imshow(img, cmap='Greys')
plt.axis("off");
plt.show()
```

upright нугасны дүрсийг харах хэрэгтэй. Дунд нь хэдэн хоосон пиксел байж болно. vertices нь тийм ч өтгөн биш учраас энэ нь хэвийн зүйл юм

1-р Асуудалыг дуусгахын тулд `transform_rigid()` -ийг ашиглаж, bunny-г ээлжлэн хийцгээе.

Цагны чиглэл дэх **y-тэнхлэг** -ийн тухай 3D цэгийг ээлжлэн оруулдаг `rotate_by_theta()` -ийг бөглөнө үү (дээрээс нь харахад). Та зохих ээлжийн матрицыг гаргаж ирээд `transform_rigid()` ашиглан хэрэгжүүлэх хэрэгтэй болно

## Cell 34

```python
def rotate_by_theta(xyz: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Rotate a (batch of) points / vectors.

    Args:
        xyz: 3D points of shape (N, 3)
        theta: scalar angle value in degrees. Shape: ()

    Returns:
        xyz_trans: transformed points of shape (N, 3).
    """
    # Градусаас радиан руу хөрвүүлэх
    theta_rad = theta * torch.pi / 180.0

    cos_t = torch.cos(theta_rad)
    sin_t = torch.sin(theta_rad)

    # Y тэнхлэгийн эргэн тойронд ЦАГНЫ ЧИГЛЭЛД (clockwise from above) эргэлтийн матриц
    # Clockwise = sin-ийн тэмдгийг солих:
    # [ cos θ,  0, -sin θ]
    # [   0,    1,    0  ]
    # [ sin θ,  0,  cos θ]
    R = torch.zeros(4, 4, dtype=xyz.dtype)
    R[0, 0] =  cos_t
    R[0, 2] = -sin_t
    R[1, 1] =  1.0
    R[2, 0] =  sin_t
    R[2, 2] =  cos_t
    R[3, 3] =  1.0

    # Homogenize: (N, 3) → (N, 4)
    ones = torch.ones(xyz.shape[0], 1, dtype=xyz.dtype)
    xyz_hom = torch.cat([xyz, ones], dim=-1)

    # transform_rigid ашиглах
    xyz_trans_hom = transform_rigid(xyz_hom, R)

    # Homogeneous координатаас буцаах: (N, 4) → (N, 3)
    xyz_trans = xyz_trans_hom[:, :3]

    return xyz_trans

# Энэ функц нь 1 оноотой.
check_function("rotate_by_theta",
               rotate_by_theta,
               [torch.tensor([[0., 0., 1]]), torch.tensor(90.)],
               [torch.tensor([[-1., 0., 0.]])])
```

Бид ээлжит bunny-г анимэйшн хийх аргыг ашиглана!

**Өгөгдсөн `animate_bunny()` арга**-ийг өөрчлөх шаардлагагүй


## Cell 36

```python
def animate_bunny(verts, img_resolution=(100, 100)):
    frames = []
    for theta in range(0, 360, 10):
        rotated_verts = rotate_by_theta(verts, torch.tensor(theta))
        v_hom = homogenize_points(rotated_verts)
        xyz_cam_hom = transform_world2cam(v_hom, test_cam2world)
        xy_pix_hom = project(xyz_cam_hom, test_K)

        image = discretize_normalized_2d_pointcloud_to_img(
                    xy_pix_hom.cpu()[..., :2],
                    img_resolution=img_resolution)
        frames.append([image])

    return AnimationWrapper(rows=1, cols=1, frames=frames)

rotating_bunny_animation = animate_bunny(verts)
rotating_bunny_animation.generate()
rotating_bunny_animation.anim
```

y-тэнхлэгийн талаар bunny silhouette эргэх цаг мэргэн харах ёстой (`Up` чиглэл)

Хэрэв үүнийг харвал өөрчлөх аргыг хэрэгжүүлэх нь зөв байх! Дараагийн асуудлыг үргэлжлүүлэн шийдэх хэрэгтэй.

# 2. Structured Light

Бид одоо эдгээр хувиргалтуудыг бүтэцтэй гэрлийг ашиглан гүн сэргээх асуудал дээр хэрэгжүүлэх болно.

Зохион байгуулалттай гэрлийн зохион байгуулалтын бодит ертөнцийн жишээ бол Kinect юм.

Kinect нь камер болон проектороос бүрдэнэ. Үүнийг доорх дүрсээр харуулав. Проектор нь дэлхий дээр (инфрастай спектрт бидний нүдэнд үл үзэгдэх байдлаар) гэрлийн зохион байгуулалттай загварыг гэрэлтүүлдэг.
Камер нь энэ загварыг харж, гэрэл геометрийн дээгүүр хэрхэн давхрана гэдгийг ажигладаг.

![](https://drive.google.com/uc?id=1fA-L1Sf5QnCj9J0VJFcc4zbBxmjrL8v4)

## 2.1. Simulating a Light Projector

### Бид мотоциклийн дүр зургийг энд татаж авах, боловсруулах болно

## Cell 42

```python
# Эхлэхийн өмнө бидний ашиглах мотоциклийн дүр зургийг татаж авахаар энэ эсийг ажиллуул.

import scipy.io as sio
import requests
import cv2
import os

def download(url, fn):
    r = requests.get(url)
    if r.status_code == 200:
        open(fn, 'wb').write(r.content)
        print("{} downloaded: {:.2f} KB".format(fn, len(r.content)/1024.))
    else:
        print("url not found:", url)

os.makedirs('Motorcycle-perfect', exist_ok=True)
download('http://6.869.csail.mit.edu/sp22/pset2_data/Motorcycle-perfect/rgb_camera_view.png', 'Motorcycle-perfect/rgb_camera_view.png')
download('http://6.869.csail.mit.edu/sp22/pset2_data/Motorcycle-perfect/stripe_lights.png', 'Motorcycle-perfect/stripe_lights.png')
download('http://6.869.csail.mit.edu/sp22/pset2_data/Motorcycle-perfect/z_camera_view.mat', 'Motorcycle-perfect/z_camera_view.mat')
download('http://6.869.csail.mit.edu/sp22/pset2_data/Motorcycle-perfect/z_projector_view.mat', 'Motorcycle-perfect/z_projector_view.mat')

def make_motorcycle_scene(scale=0.2):

    f0 = 3979.911  # фоккал урт нь (пиксел)

    d = 193.001  # үндсэн шугам (мм)

    cx_c, cy_c = (1244.772, 1019.507)  # камерын гол цэгийн координатууд
    cx_p, cy_p = (1369.115, 1019.507)

    Z_p_img = sio.loadmat("./Motorcycle-perfect/z_projector_view.mat")["z_p_img"]
    Z_c_img = sio.loadmat("./Motorcycle-perfect/z_camera_view.mat")["z_c_img"]
    rgb_c_img = cv2.imread("./Motorcycle-perfect/rgb_camera_view.png")

    ksize = int(1.0 / scale) * 2 + 1
    Z_p_img = cv2.GaussianBlur(Z_p_img, (ksize, ksize), 0)
    Z_p_img = cv2.resize(Z_p_img, (0, 0), fx=scale, fy=scale)

    Z_c_img = cv2.GaussianBlur(Z_c_img, (ksize, ksize), 0)
    Z_c_img = cv2.resize(Z_c_img, (0, 0), fx=scale, fy=scale)

    rgb_c_img = cv2.GaussianBlur(rgb_c_img, (ksize, ksize), 0)
    rgb_c_img = cv2.resize(rgb_c_img, (0, 0), fx=scale, fy=scale)

    f = f0 * scale
    cx_c = cx_c * scale
    cy_c = cy_c * scale
    cx_p = cx_p * scale
    cy_p = cy_p * scale

    img_size = Z_p_img.shape

    proj_intrinsics = torch.tensor([[0.,  f,  cy_p],
                                    [f,  0.,  cx_p],
                                    [0., 0.,   1.]], device=device)

    cam_intrinsics = torch.tensor([[0.,  f,  cy_c],
                                  [f,  0.,  cx_c],
                                  [0., 0.,   1.]], device=device)

    proj_extrinsics = torch.tensor([[1.0,  0.,  0., 0.],
                                    [0.,  -1.,  0., 0.],
                                    [0.,   0., -1., 0.],
                                    [0.,   0.,  0., 1.]], device=device)

    cam_extrinsics = torch.tensor([[1.0,  0.,  0., -d],
                                  [0.,  -1.,  0., 0.],
                                  [0.,   0., -1., 0.],
                                  [0.,   0.,  0., 1.]], device=device)

    return Scene(rgb_ground_truth=torch.tensor(rgb_c_img),
                z_proj_ground_truth=torch.tensor(Z_p_img).float(),
                z_cam_ground_truth=torch.tensor(Z_c_img).float(),
                cam_extrinsics=cam_extrinsics.float(),
                cam_intrinsics=cam_intrinsics.float(),
                proj_extrinsics=proj_extrinsics.float(),
                proj_intrinsics=proj_intrinsics.float())

motorcycle_scene = make_motorcycle_scene(scale=0.04)
motorcycle_scene_large = make_motorcycle_scene(scale=0.2)
```

Бид эхлээд нэг проектор пикселийн гэрлийг хангадаг лазерын проекторыг дуурайлгахыг хичээдэг. Өөрөөр хэлбэл проекторын зургийн зай `uv_p` дээр өгөгдсөн цэгийг камерын зургийн орон зай дээр асаах тохирох цэгийг ол.

Бид дараах алхмуудыг хийх болно:

1. `unproject` `uv_p` проектор-орон зайн `xy_p` авах (3D цэг проекторын үүсэлтэй харьцуулахад)
2. `cam2world()``-ийг ашиглан _проектор_`-ын экстрим матрицыг ашиглан `xy_w` (дэлхийн гарал үүсэлтэй харьцуулахад 3D цэг) хэрэглэх
3. `world2cam()`-ийг ашиглан _camera_`-ийн extrinsic матрицыг ашиглан `xy_c` (камерын үүсэлтэй харьцуулахад 3D цэг) хэрэглэх
4. `uv_c` авахын тулд _camera_`s intrinsic матрицтай `project()`-ийг ашиглах (2D цэг камерын дүрс-огторгуй дээр)

Бид 1-р асуудал дээр `cam2world()`, `world2cam()` болон `project()`-ыг аль хэдийн хийсэн.

Энд алга болсон хэсэг нь `unproject()` байна. Дараагийн даалгавар бол үүнийг бөглөх юм:

### 2.1. (a) The "unproject" Function
Та одоо х, y пикселийн координатуудыг авч, 3D камерын координат руу өргөх функцийг ```unproject``` гэж бичнэ.

Камерын координатаар 3D координатыг төсөөлөхөд зориулсан дараах тэгшитгэлийг эргэн саная. $\mathbf{X}$ to _homogeneous_ пикселийн координатууд:

$$
\begin{align}
    \begin{pmatrix}
    f \cdot X + Z \cdot p_x \\
    f \cdot Y + Z \cdot p_y\\
    Z
    \end{pmatrix} &= \mathbf{K} [\mathbf{I} | \mathbf{0} ]
    \begin{pmatrix}
    X \\
    Y \\
    Z \\
    1
    \end{pmatrix} \\
    \begin{pmatrix}
    f \cdot X + Z \cdot p_x \\
    f \cdot Y + Z \cdot p_y\\
    Z
    \end{pmatrix} &= \mathbf{K}
    \begin{pmatrix}
    X \\
    Y \\
    Z
    \end{pmatrix}
\end{align}
$$

Хоёр талд нь $\mathbf{K}^{-1}$ гэсэн эсрэг талыг хэрэгжүүлэх нь бид харж байна

$$
\begin{align}
    \begin{pmatrix}
    X \\
    Y \\
    Z
    \end{pmatrix} &= \mathbf{K}^{-1}
    \begin{pmatrix}
    f \cdot X + Z \cdot p_x \\
    f \cdot Y + Z \cdot p_y\\
    Z
    \end{pmatrix} \\
    \begin{pmatrix}
    X \\
    Y \\
    Z
    \end{pmatrix} &= Z \cdot \mathbf{K}^{-1}
    \begin{pmatrix}
    \frac{f \cdot X}{Z} + p_x \\
    \frac{f \cdot Y}{Z} + p_y\\
    1
    \end{pmatrix} \\
    \mathbf{X} &= Z \cdot \mathbf{K}^{-1}
    \begin{pmatrix}
    x_{pix} \\
    y_{pix} \\
    1
    \end{pmatrix}
\end{align}
$$

Энэ нь 3D дэлхийн координатуудыг тэдний пикселийн координатууд болон гүнтэй нь туяаны дагуу зохицуулдаг бөгөөд доороос яг хэрэгжүүлэх ёстой зүйл юм

## Cell 45

```python
def unproject(
    uv_pix: torch.Tensor,
    z: torch.Tensor,
    intrinsics: torch.Tensor
    ) -> torch.Tensor:
    """Unproject (lift) 2D пикселийн координатууд x_pix ба per-pixel z координат
    to 3D points in camera coordinates.

    Args:
        uv_pix: 2D pixel coordinates of shape (N, 2)
        z: per-pixel depth, defined as z coordinate of shape (N,)
        intrinsics: camera intrinsics of shape (3, 3)

    Returns:
        xyz_cam: points in 3D camera coordinates. Shape (N, 3)
    """
    # K^{-1} @ [u, v, 1]^T → normalized ray, дараа z-ээр үржүүлнэ
    K_inv = torch.inverse(intrinsics)

    # float руу хөрвүүлэх (uv_pix integer байж болно)
    uv_pix = uv_pix.float()

    uv_hom = torch.cat([uv_pix, torch.ones(uv_pix.shape[0], 1,
                        dtype=uv_pix.dtype, device=uv_pix.device)], dim=-1)  # (N,3)
    rays = (K_inv @ uv_hom.T).T  # (N,3), z=1 ray
    xyz_cam = rays * z.unsqueeze(-1)  # (N,3)
    return xyz_cam

# Энэ функц нь 2 оноотой.
check_function("unproject",
                unproject,
                [torch.tensor([[0.0, 0.0]], device=device),
                 torch.tensor([5.0], device=device),
                 torch.tensor([[0.5, 0.0, 0.5],
                               [0.0, 0.5, 0.5],
                               [0.0, 0.0, 1.0]], device=device)],
                [torch.tensor([[-5.0000, -5.0000, 5.0000]]).to(device)])
```

### 2.1. (b) Simulating Structured Light

Одоо бид 4 ширхэгийг бүгдийг нь авсан болохоор проекторын зургийн орон зайг `uv_p` авч, камерын зургийн орон зайн координат `uv_c` дээр газрын зураглах функцийг `map_projector_coord_to_camera_coord` гэж бичье.

## Cell 47

```python
def map_projector_coord_to_camera_coord(
    uv_p: torch.Tensor,
    z_p: torch.Tensor,
    proj_extrinsics: torch.Tensor,
    proj_intrinsics: torch.Tensor,
    cam_extrinsics: torch.Tensor,
    cam_intrinsics: torch.Tensor
  ) -> torch.Tensor:
    """Проекторын зургийн орон зай дээрх координатыг 2.1-д заасан 4 алхмыг даган камерын зургийн орон зай руу газрын зураглах


     Args:
        uv_p: 2D pixel coordinates of shape (N, 2)
        z_p: corresponding pixel depths, defined as z coordinate of shape (N,)
        proj_extrinsics: projector`s extrinsics of shape (4, 4)
        proj_intrinsics: projector`s intrinsics of shape (3, 3)
        cam_extrinsics: camera`s extrinsics of shape (4, 4)
        cam_intrinsics: camera`s intrinsics of shape (3, 3)

     Returns: tuple(uv_c, z_c) where
        uv_c: 2D pixel coordinates of shape (N, 2)
        z_c: corresponding depths as seen by the camera (N,)
    """

#
    # Энэ даалгаврыг биелүүлэхийн тулд дараах алхмуудыг хийнэ:
    #
    # 1. Unproject проекторын зургийн uv_p xy_p авах
    # (3D координатууд проекторын үүсэлтэй харьцуулахад)
    #
    # 2. дэлхийн координатууд (xy_w) xy_p хувиргана.
    #
    # 3. xy_w камерын координат руу хувиргах (xy_c).
    # (3D кориднатууд камерын үүсэлтэй харьцуулахад)
    #
    # 4. Камерын зургийн орон зай дээр төсөл хэрэгжүүлэх.
    #
    # (Та өмнө нь өөрийн оноог ижилсүүлэх/дехомжениз хийх хэрэгтэй байж болох юм
    #тодорхой хувиргалтыг хэрэгжүүлэх)

    #

    # Кодоо энд бичээд доорх босго командыг хасна уу.
    # Алхам 1: Проекторын зургийн координатыг 3D болгох (проекторын орон зайд)
    xyz_proj = unproject(uv_p, z_p, proj_intrinsics)           # (N, 3)

    # Алхам 2: Проекторын орон зайгаас дэлхийн орон зай руу
    xyz_proj_hom = homogenize_points(xyz_proj)                  # (N, 4)
    xyz_world_hom = transform_cam2world(xyz_proj_hom, proj_extrinsics)  # (N, 4)

    # Алхам 3: Дэлхийн орон зайгаас камерын орон зай руу
    xyz_cam_hom = transform_world2cam(xyz_world_hom, cam_extrinsics)    # (N, 4)

    # Алхам 4: Камерын зургийн орон зай дээр проекц хийх
    uv_cam_hom = project(xyz_cam_hom, cam_intrinsics)          # (N, 3)
    uv_cam = uv_cam_hom[:, :2]                                  # (N, 2)
    z_cam = xyz_cam_hom[:, 2]
    return (uv_cam, z_cam)

# Энэ функц нь 3 оноотой.
check_function("map_projector_coord_to_camera_coord",
              map_projector_coord_to_camera_coord,
              [torch.tensor([[1.0, 1.0]], device=device),

               torch.tensor([2.0], device=device),

               torch.tensor([[1., 0., 0., 0. ],
                             [0., -1., 0., 0.],
                             [0., 0., -1., 4.],
                             [0., 0., 0., 1. ]], device=device),

               torch.tensor([[0.5, 0.0, 0.5],
                             [0.0, 0.5, 0.5],
                             [0.0, 0.0, 1.0]], device=device),

               torch.tensor([[1., 0., 0.,  2.],
                             [0., -1., 0., 0.],
                             [0., 0., -1., 4.],
                             [0., 0., 0., 1.]], device=device),

               torch.tensor([[0.5, 0.0, 0.5],
                             [0.0, 0.5, 0.5],
                             [0.0, 0.0, 1.0]], device=device)],

              [torch.tensor([[0.5, 1.0]], device=device),

               torch.tensor([2.0], device=device)])
```

Дараа нь бид `render_scene_with_projected_light()` хэрэглээний аргыг өгсөн бөгөөд энэ нь проекторын пиксел координат бүр дээр `map_projector_coord_to_camera_coord()` аргыг ашиглан камерын дүрс дээрх `uv_p uv_c` -ийг олох, дараа нь тухайн байрлалд гэрлийн үнэ цэнийг хуримтлуулах болно.

Нэг камерын координат руу газрын зураг хийдэг олон проекторын координатууд байж болохыг анхаараарай. (Энэ тохиолдолд бидний хэрэглээний арга аль гэрлийн үнэ цэнийг ашиглах ёстойг мэдэхийн тулд гүнзгийрүүлэн авч үздэг)

**Энэ хэсгийг өөрчлөх хэрэггүй**

## Cell 49

```python
def render_scene_with_projected_light(
    light_image,
    z_proj,
    z_cam_gt,
    proj_extrinsics,
    proj_intrinsics,
    cam_extrinsics,
    cam_intrinsics):
    """
      light_image: per-pixel light intensity from the projector. Shape: (W, H)
      z_proj: per-pixel depths as seen from the projector. Shape: (W, H)
      proj_extrinsics: projector`s extrinsics of shape (4, 4)
      proj_intrinsics: projector`s intrinsics of shape (3, 3)
      cam_extrinsics: camera`s extrinsics of shape (4, 4)
      cam_intrinsics: camera`s intrinsics of shape (3, 3)

      Returns:
        image of the scene rendered with the provided structured light_image. Shape: (W, H)
    """
    assert (isinstance(light_image, torch.Tensor))

    W, H = light_image.shape

    # Make a set of inputs.
    (u_p, v_p) = torch.meshgrid(
                        torch.arange(0, W),
                        torch.arange(0, H),
                        indexing='ij')

    uv_p = torch.stack([u_p, v_p], axis=-1).reshape((-1, 2))
    z_proj = z_proj.flatten()

    light_vals = light_image.flatten()

    # To save on compute, only go through non-zero pixels in
    # the light image.
    #
    non_zero_indices = light_vals.nonzero()[:, 0]

    light_vals = light_vals[non_zero_indices]
    uv_p = uv_p[non_zero_indices, :]
    z_proj = z_proj[non_zero_indices]

    uv_c, z_cs = map_projector_coord_to_camera_coord(
        uv_p,
        z_proj,
        proj_extrinsics,
        proj_intrinsics,
        cam_extrinsics,
        cam_intrinsics)

    rendered_image = torch.zeros((W, H))
    num_samples = torch.zeros((W, H))

    log_progress = (light_vals.shape[0] > 500)
    pbar = tqdm.tqdm(
            total=light_vals.shape[0],
            position=0,
            leave=True,
            desc="Rendering projected light") if log_progress else None

    uv_c = uv_c.round().int()

    # Set depth error to 1% of mean absolute GT depth.
    abs_depth_buffer_error = 0.01 * (z_cam_gt).mean()

    for ((u_c, v_c), z_c, light_val) in zip(uv_c, z_cs, light_vals):
        pbar.update(1) if log_progress else None
        if W > u_c >= 0 and H > v_c >= 0 and abs(z_cam_gt[u_c, v_c] - z_c) < abs_depth_buffer_error:
          rendered_image[u_c, v_c] += light_val
          num_samples[u_c, v_c] += 1

    pbar.close() if log_progress else None

    rendered_image = rendered_image / num_samples
    rendered_image[rendered_image.isnan()] = 0.0

    return rendered_image
```

Одоо үүнийг үйл ажиллагаа явуулж, проектороосоо туузны загварыг гэрэлтүүлж, хажууд нь камерын зургаа харцгаая.

## Cell 51

```python
# Load striped lights (single-channel)
stripe_lights_image = cv2.imread("./Motorcycle-perfect/stripe_lights.png")[:, :, 0]

W, H, C = motorcycle_scene_large.rgb_ground_truth.shape
stripe_lights_image = cv2.resize(stripe_lights_image, (H, W))

# Render scene with projected light
cam_image = render_scene_with_projected_light(
    torch.tensor(stripe_lights_image),
    motorcycle_scene_large.z_proj_ground_truth,
    motorcycle_scene_large.z_cam_ground_truth,
    motorcycle_scene_large.proj_extrinsics,
    motorcycle_scene_large.proj_intrinsics,
    motorcycle_scene_large.cam_extrinsics,
    motorcycle_scene_large.cam_intrinsics)

# Plot the images
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

ax1.imshow(cam_image.numpy(), cmap="gray")
ax1.set_title('Camera View')

ax2.imshow(stripe_lights_image, cmap="gray")
ax2.set_title('Projector Image')

plt.show()
```

Та проекторын дүрс дэх шулуун туузнууд нь тухайн газар дээр дүрслэгдсэнээр чичирч эргэхийг харах хэрэгтэй.

## 2.2 Depth from Single-Pixel Laser

Одоогоор бид камерын координатуудад проекторын координатуудыг газрын зураглах боломжтой болсон, *жинхэнэ гүнийг өгсөн* scene.

Энэ газрын зураг нь гүнээс шалтгаалдаг гэдгийг бид мэддэг болохоор, хэрэв бид энэ мэс заслын *inverse* -г гаргаж ирвэл яах вэ?
Бид хос тохируулах координат өгсөн гүнийг ойлгож чадах уу? Тийм ээ! Үүнийг **triangulation** гэж нэрлэдэг бөгөөд бид энэ талаар хялбаршуулсан хувилбарыг хэрэгжүүлэх болно.

Үүнийг гүйцэлдүүлэхийн тулд бидэнд хоёр хэсэг хэрэгтэй:
1. Тохирох хос проектор болон камерын координатыг `uv_p`, `uv_c` зэргийг харгалзан үзээд, гүнийг (`infer_depth_from_matched_coords()`)
2. Гэрлийн загварыг (`light_generator_fn()`) ийм аргаар бий болгох арга юм. Бид камерын энэ төсөөлсөн загварыг (`decoder_fn()`)-ийн нүдээр харахаас _decode_ нэг буюу хэд хэдэн хос тохирох координатуудыг хийж чадна.


### 2.2 (a) Inferring Depth from Coordinate Pairs


Даалгавар бол `infer_depth_from_matched_coords()` аргыг гүйцээх явдал юм.

Бид лекцтэй төстэй үйл явцыг дагаж, ижил гурвалжингийн шинж чанарыг ашиглах болно. Энэ ямар харагдаж байгаа бүдүүвч зураг байна:

![](https://drive.google.com/uc?id=1oQKFGak8iiEG0DlEuzKeHDBvJUovvLvy)

## Cell 55

```python
def infer_depth_from_matched_coords(
    uv_c: torch.Tensor,
    uv_p: torch.Tensor,
    proj_extrinsics: torch.Tensor,
    proj_intrinsics: torch.Tensor,
    cam_extrinsics: torch.Tensor,
    cam_intrinsics: torch.Tensor
    ) -> torch.Tensor:
    """
      Args:
        uv_c: camera image positions in pixel coordinates of shape (N, 2)
        uv_p: projector image positions in pixel coordinates of shape (N, 2)
        proj_extrinsics: projector`s extrinsic matrix of shape (4, 4)
        proj_intrinsics: projector`s intrinsic matrix of shape (3, 3)
        cam_extrinsics: camera`s extrinsic matrix of shape (4, 4)
        cam_intrinsics: camera`s intrinsic matrix of shape (3, 3)

      Returns:
        z_c: inferred depths w.r.t the camera`s origin (N,)
    """

    # float руу хөрвүүлэх
    uv_c = uv_c.float()
    uv_p = uv_p.float()

    K_c_inv = torch.inverse(cam_intrinsics)
    K_p_inv = torch.inverse(proj_intrinsics)

    uv_c_hom = torch.cat([uv_c, torch.ones(uv_c.shape[0], 1,
                          dtype=uv_c.dtype, device=uv_c.device)], dim=-1)
    uv_p_hom = torch.cat([uv_p, torch.ones(uv_p.shape[0], 1,
                          dtype=uv_p.dtype, device=uv_p.device)], dim=-1)

    d_c_local = (K_c_inv @ uv_c_hom.T).T
    d_p_local = (K_p_inv @ uv_p_hom.T).T

    R_c = cam_extrinsics[:3, :3]
    R_p = proj_extrinsics[:3, :3]

    d_c_world = (R_c @ d_c_local.T).T
    d_p_world = (R_p @ d_p_local.T).T

    O_c = cam_extrinsics[:3, 3]
    O_p = proj_extrinsics[:3, 3]
    dO = O_p - O_c

    dc_x_dp = torch.linalg.cross(d_c_world, d_p_world)
    dO_x_dp = torch.linalg.cross(
        dO.unsqueeze(0).expand_as(d_p_world), d_p_world)

    t_c = (dO_x_dp * dc_x_dp).sum(dim=-1) / \
          (dc_x_dp * dc_x_dp).sum(dim=-1)

    z_c = t_c * d_c_local[:, 2]
    return z_c

# Энэ функц нь 3 оноотой.
check_function("infer_depth_from_matched_coords",
                infer_depth_from_matched_coords,
                [torch.tensor([[1.0, 1.0], [1.0, 0.6]], device=device),

                torch.tensor([[1.0, 0.5], [1.0, 0.5]], device=device),

                torch.tensor([[1., 0., 0.,  0. ],
                              [0., 1., 0., 0.],
                              [0., 0., 1., 4.],
                              [0., 0., 0.,  1. ]], device=device),

                torch.tensor([[0.0, 0.5, 0.5],
                              [0.5, 0.0, 0.5],
                              [0.0, 0.0, 1.0]], device=device),

                torch.tensor([[1., 0., 0.,  -2.],
                              [0., 1., 0., 0.],
                              [0., 0., 1., 4.],
                              [0., 0., 0., 1.]], device=device),

                torch.tensor([[0.0, 0.5, 0.5],
                              [0.5, 0.0, 0.5],
                              [0.0, 0.0, 1.0]], device=device)],

                [torch.tensor([2.0, 10.0], device=device)])
```

Бидэнд хамгийн сүүлд хэрэгтэй зүйл бол хос арга юм. Энэ нь зохион байгуулалттай гэрлийн загварыг бий болгодог, мөн камераар харагдаж буй дүрсийг харгалзан хос тохируулах координатыг сэргээдэг арга юм.

Бидний зорилго бол тохирох хос координатуудыг сэргээхэд хялбар байдлаар гэрлийн загварыг бий болгох явдал гэдгийг санаарай.

Энэ жишээний хувьд бид үүнд хамгийн энгийн хариултыг хэрэгжүүлэх болно. Проекторын дүрс бүр ганц пиксел асаасан байдаг (өөрөөр хэлбэл лазер заагч шиг). Ингэснээр камерын дүрст хамгийн ихдээ нэг пиксел гэрэлтэж байна. Ойлгомжгүй зүйл гэж үгүй.

Бид та бүхэнд дараах чиг үүргийг хэрэгжүүлэх ажлыг хангаж байна.

**Та эдгээр арга барилыг өөрчлөх шаардлагагүй**

1. `per_pixel_laser_light_fn()`: Проекторын хувьд тус бүрдээ ганц 0 биш пикселтэй цуврал зураг үүсгэдэг. Бид үүний тулд python _generators_ ашигладаг. [энд](https://www.learnpython.org/en/Generators) генераторуудын тухай

## Cell 57

```python
def per_pixel_laser_light(W, H):
    (u_ps, v_ps) = torch.meshgrid(
          torch.arange(0, W, step=1),
          torch.arange(0, H, step=1),
          indexing='xy')

    uv_p = torch.stack([u_ps, v_ps], axis=-1).reshape((-1, 2))

    for (u_p, v_p) in uv_p:
        light_image = torch.zeros((W, H))

        light_image[u_p, v_p] = 1

        yield (light_image, None)

def laser_decoder_fn(light_image, camera_image, extra_info=None):
  # Since we only expect a single pixel to be lit up, we`ll
  # just use `nonzero` to get the coordinates of that pixel.
  #
  uv_p = light_image.nonzero()
  uv_c = camera_image.nonzero()

  if (uv_c.shape[0] == 0):
    return None, None

  return uv_p, uv_c
```

### Putting these Together

Одоо бид энэ бүх хэсгийг нэгтгэн, газрын зургийг олж авч чадна!


Бид хос бүтэцтэй гэрлийн генератор болон декодерын аргыг авдаг `recover_depth_map()` аргыг өгсөн.

Үр дүнгээ харахын тулд доорх хоёр эсийг зүгээр л ажиллуул. Хэрэв таны хэрэгжүүлэх
`infer_depth_from_matched_coordinates` зөв, та сайн гүнзгий сэргээх анимэйшн харах болно.

## Cell 59

```python
def recover_depth_map(
    W, H,
    structured_light_fn,
    decoder_fn,
    z_proj_gt,
    z_cam_gt,
    rgb_gt,
    proj_extrinsics,
    proj_intrinsics,
    cam_extrinsics,
    cam_intrinsics,
    plot_skip = 1
    ):

    camera_depth_image = torch.ones((W, H)) * torch.nan

    frames = []

    pbar = tqdm.tqdm(position=0, leave=True, desc="Recovering depth with light image")
    for index, (light_image, extra_info) in enumerate(structured_light_fn(W, H)):
        simulated_camera_image = render_scene_with_projected_light(
                                    light_image,
                                    z_proj_gt,
                                    z_cam_gt,
                                    proj_extrinsics,
                                    proj_intrinsics,
                                    cam_extrinsics,
                                    cam_intrinsics)

        uv_p, uv_c = decoder_fn(light_image, simulated_camera_image, extra_info)

        if (uv_c is None):
          continue

        z_cam = infer_depth_from_matched_coords(
                    uv_c,
                    uv_p,
                    proj_extrinsics,
                    proj_intrinsics,
                    cam_extrinsics,
                    cam_intrinsics)

        u_c, v_c = uv_c.permute((1, 0))
        camera_depth_image[u_c, v_c] = z_cam

        if (index % plot_skip == 0):
          pbar.update(plot_skip)
          frames.append([rgb_gt.numpy(), light_image.numpy(), simulated_camera_image.numpy(), camera_depth_image.clone().numpy()])

    depth_animation = AnimationWrapper(rows=2, cols=2, frames=frames)
    axes = depth_animation.get_axes()
    axes[0].set_title("Camera view with natural lighting")
    axes[1].set_title("Projector view of projected light")
    axes[2].set_title("Camera view of projected light")
    axes[3].set_title("Recovered depth map")

    return (camera_depth_image, depth_animation)
```

## Cell 60

```python
W, H = motorcycle_scene.z_proj_ground_truth.shape

# Recover a depth map using the laser light generator and decoder method
z_recovered, depth_animation = recover_depth_map(
    W, H,
    per_pixel_laser_light,
    laser_decoder_fn,
    motorcycle_scene.z_proj_ground_truth,
    motorcycle_scene.z_cam_ground_truth,
    motorcycle_scene.rgb_ground_truth,
    motorcycle_scene.proj_extrinsics,
    motorcycle_scene.proj_intrinsics,
    motorcycle_scene.cam_extrinsics,
    motorcycle_scene.cam_intrinsics,
    plot_skip = 100)

# Display a progressive animation of the accumulated depth map
depth_animation.generate()
depth_animation.anim
```

Бид зохион байгуулалттай гэрлийн дүрсүүдийн багцыг үзэж, гүн газрын зураг дээр нэмэх үед гүн эдгэрэлтийн анимэйшнийг харах хэрэгтэй.

## 2.3 Depth from Structured Light

Лазер гэрлийн арга нь гоёмсог. Тохирох хосыг кодлох амархан.

Гэхдээ энэ нь маш *үр ашиггүй* гэдгийг та анзаарсан байх. 1024x1024 зургийн хувьд та **сая** гэрлийн зураг дээр гаргах хэрэгтэй болно. Энэ нь практикт ашиглах боломжгүй болгож байгаа юм. (Үнэхээр өндөр хүчин чадалтай лазер байхгүй бол, харин дараа нь дүр зургаа гал дээр тавьж болох юм)

Практикт бид зураг тус бүрт илүү олон хосыг олж авахын тулд гэрлийн загвар эсвэл янз бүрийн гэрлийн дохиог ашигладаг.


### 2.3. (a) Efficient Generator & Decoder Functions

Дараагийн (мөн эцсийн) даалгавар бол илүү үр дүнтэй хос арга барилыг гаргаж ирэх явдал юм.

`my_structured_light_generator_fn()` болон `my_decoder_fn()` гэж бөглөнө үү. Тухайн үйл явдлыг үзүүлэхдээ гэрэлтүүлгийн загвар тань ямархуу харагдаж байгааг мэдэхийн тулд та `render_scene_with_structured_light()` гэж дуудаж болно гэдгийг санаарай.

## Cell 64

```python
# def my_structured_light_generator_fn(W: int, H: int) -> Iterable[Tuple[torch.Tensor, Optional[Any]]]:
#     """
#       Args:
#         W: width of the projector image in pixels
#         H: height of the projector image in pixels

#       Yields, 1 or more times, a tuple of :
#         light_image: image to be projected of shape (W, H)
#         extra_info: optional extra info to be passed onto the decoder fn.
#                     Use `None` if you don`t need this output.

#       Note:
#         This function is meant to be a python `generator`. Instead of using
#         `return`, you can use `yield` to return an image as many times as you want.
#         This feature is handy since you can use a single pattern if you want, or an
#         arbitrary number of different patterns (just remember to write your decoder
#         accordingly).
#         Alternatively, you can simply return a list of images (but generators are
#         significantly more memory-efficient)
#     """

#    #
#     # Сануулга:
#     #
#     # Бидний энгийн дуураймал зохион байгуулалтын хувьд бидэнд `төгс` тусгал байгааг анхаарна уу.
#     # Өөрөөр хэлбэл, бид яг бидний төсөөлж буй гэрлийн үнэ цэнийг сэргээдэг, зөвхөн өөр
#     # камер дээр байр сууриа.
#     #
#     # Та үүнийг давуу талаа ашиглан _single_ гэрэл зургийг ашиглан гүнзгийрүүлэн сэргээх боломжтой.
#     #
#     # uv_p функц болох дохиог төсөөлөх талаар бодож үзээрэй. Ингэснээр та
#     # зөвхөн гэрлийн үнэ цэнийг харснаар декодерт тохирох хосыг амархан олж чадна
#     # uv_c бүр дээр (uv_p аль координат нь үл зохицдог вэ?)
#     #
#     #
#     # Үүнээс гадна та өгөгдсөн зурвасын загварыг ашиглаж болно, мөн `скан`
#     # хайчилбар нь ирмэгийн илрүүлэлтийг кодлохын зэрэгцээ тохируулагч хосыг кодлох.
#     # Энэ арга нь биднээс хойш бодит ертөнцийн нөхцөл байдалд хэрэглэгддэг зүйлд илүү ойр байдаг
#     # Төгс тусгалын загварыг бодож чадахгүй.
#     #


#     # Кодоо энд бичээд доорх босго командыг хасна уу.
#     u_vals = torch.arange(W, dtype=torch.float32).unsqueeze(1).expand(W, H)  # (W,H)
#     light_image = u_vals / (W - 1)   # [0, 1] range
#     yield (light_image, W)

# def my_decoder_fn(
#     light_image: torch.Tensor,
#     camera_image: torch.Tensor,
#     extra_info: Any = None
#     ) -> Tuple[torch.Tensor, torch.Tensor]:
#     """
#       Args:
#         light_image: projector`s light image generated from the generator_fn
#         camera_image: camera image of the projected light
#         extra_info: optional extra information from the generator fn (See above)

#       Returns (a tuple of):
#         uv_p: list of pixel coordinates on the projector`s image space with shape (N, 2)
#         uv_c: corresponding list of pixel coordinates on the camera`s image space with shape (N, 2)

#         You can return (None, None) if no correspondences can be found.

#       Note: N can be whatever number of pairs you are able to decode from a
#             single pair of structured light image and corresponding camera image.
#             N could be 1 or 10000. The higher N is, the more efficient your
#             structured light pattern.
#     """

#     W = extra_info if extra_info is not None else light_image.shape[0]

#     threshold = 1e-3
#     lit_mask = camera_image > threshold

#     # FLOAT биш LONG байх ёстой
#     uv_c = lit_mask.nonzero()   # <-- .float() устгана

#     if uv_c.shape[0] == 0:
#         return None, None

#     u_c_int = uv_c[:, 0]
#     v_c_int = uv_c[:, 1]

#     intensity = camera_image[u_c_int, v_c_int]

#     u_p = (intensity * (W - 1)).round().long()

#     # uv_p мөн integer tensor байх хэрэгтэй
#     uv_p = torch.stack([u_p, uv_c[:, 1]], dim=-1).long()

#     return uv_p, uv_c
```

## Cell 65

```python
# def my_structured_light_generator_fn(W, H):
#     # Baseline X тэнхлэгт → image-д col (H тэнхлэг) дагуу gradient
#     h_vals = torch.linspace(0, 1, H)                        # (H,)
#     pattern = h_vals[None, :].expand(W, H).clone().float()  # (W, H)
#     yield (pattern, (W, H))


# def my_decoder_fn(light_image, camera_image, extra_info=None):
#     W, H = extra_info

#     valid_mask = ~camera_image.isnan()
#     rc = valid_mask.nonzero()  # (N,2): [:,0]=row(W), [:,1]=col(H)

#     if len(rc) == 0:
#         return None, None

#     row_c = rc[:, 0].long()
#     col_c = rc[:, 1].long()

#     intensity = camera_image[row_c, col_c]  # [0,1]

#     # pattern[w, h] = h/(H-1) → col_p = intensity * (H-1)
#     col_p = torch.clamp(torch.round(intensity * (H - 1)), 0, H - 1).long()
#     row_p = row_c.clone()  # W тэнхлэгт мэдээлэл байхгүй

#     uv_c = torch.stack([row_c, col_c], dim=-1)
#     uv_p = torch.stack([row_p, col_p], dim=-1)

#     return uv_p, uv_c
```

## Cell 66

```python
# def my_structured_light_generator_fn(W, H):
#     # Pattern 1: col (v) тэнхлэгт gradient — baseline чиглэл
#     h_vals = torch.linspace(0, 1, H)
#     pattern_col = h_vals[None, :].expand(W, H).clone().float()
#     yield (pattern_col, ('col', W, H))

#     # Pattern 2: row (u) тэнхлэгт gradient
#     w_vals = torch.linspace(0, 1, W)
#     pattern_row = w_vals[:, None].expand(W, H).clone().float()
#     yield (pattern_row, ('row', W, H))


# def my_decoder_fn(light_image, camera_image, extra_info=None):
#     axis, W, H = extra_info

#     valid_mask = ~camera_image.isnan() & (camera_image > 0)
#     rc = valid_mask.nonzero()

#     if len(rc) == 0:
#         return None, None

#     row_c = rc[:, 0].long()
#     col_c = rc[:, 1].long()
#     intensity = camera_image[row_c, col_c]

#     if axis == 'col':
#         col_p = torch.clamp(torch.round(intensity * (H - 1)), 0, H - 1).long()
#         row_p = row_c.clone()
#     else:  # 'row'
#         row_p = torch.clamp(torch.round(intensity * (W - 1)), 0, W - 1).long()
#         col_p = col_c.clone()

#     uv_c = torch.stack([row_c, col_c], dim=-1)
#     uv_p = torch.stack([row_p, col_p], dim=-1)

#     return uv_p, uv_c
```

## Cell 67

```python
def my_structured_light_generator_fn(W, H):
    # col 0 → intensity 1/(H), col H-1 → intensity 1.0
    # 0 intensity-г зайлсхийхийн тулд linspace(1/(H), 1, H) ашиглана
    h_vals = torch.linspace(1.0 / H, 1.0, H)          # (H,) — 0 байхгүй
    pattern = h_vals[None, :].expand(W, H).clone().float()
    yield (pattern, (W, H))


def my_decoder_fn(light_image, camera_image, extra_info=None):
    W, H = extra_info

    valid_mask = ~camera_image.isnan() & (camera_image > 0)
    rc = valid_mask.nonzero()

    if len(rc) == 0:
        return None, None

    row_c = rc[:, 0].long()
    col_c = rc[:, 1].long()

    intensity = camera_image[row_c, col_c]  # [1/H, 1.0]

    # intensity = (col_p + 1) / H → col_p = round(intensity * H) - 1
    col_p = torch.clamp(torch.round(intensity * H) - 1, 0, H - 1).long()
    row_p = row_c.clone()

    uv_c = torch.stack([row_c, col_c], dim=-1)
    uv_p = torch.stack([row_p, col_p], dim=-1)

    return uv_p, uv_c
```

## Cell 68

```python
print("cam origin:", motorcycle_scene_large.cam_extrinsics[:3, 3])
print("proj origin:", motorcycle_scene_large.proj_extrinsics[:3, 3])
```

## Cell 69

```python
W, H = motorcycle_scene_large.z_cam_ground_truth.shape

for light_image, extra_info in my_structured_light_generator_fn(W, H):
    sim_cam = render_scene_with_projected_light(
        light_image,
        motorcycle_scene_large.z_proj_ground_truth,
        motorcycle_scene_large.z_cam_ground_truth,
        motorcycle_scene_large.proj_extrinsics,
        motorcycle_scene_large.proj_intrinsics,
        motorcycle_scene_large.cam_extrinsics,
        motorcycle_scene_large.cam_intrinsics)

    uv_p, uv_c = my_decoder_fn(light_image, sim_cam, extra_info)

    print(f"uv_p[:10]:\n{uv_p[:10]}")
    print(f"uv_c[:10]:\n{uv_c[:10]}")

    # infer_depth_from_matched_coords-аар гүн тооцоол
    z = infer_depth_from_matched_coords(
        uv_c, uv_p,
        motorcycle_scene_large.proj_extrinsics,
        motorcycle_scene_large.proj_intrinsics,
        motorcycle_scene_large.cam_extrinsics,
        motorcycle_scene_large.cam_intrinsics)

    print(f"\nz computed[:10]: {z[:10]}")

    # uv_c-ийн row, col ашиглан ground truth-тай харьцуул
    row_c = uv_c[:10, 0]
    col_c = uv_c[:10, 1]
    z_gt = motorcycle_scene_large.z_cam_ground_truth[row_c, col_c]
    print(f"z_gt[:10]:      {z_gt}")

    print(f"\nlight_image sample (row 0..9, col 0): {light_image[:10, 0]}")
    print(f"sim_cam sample (row 0..9, col 0):    {sim_cam[:10, 0]}")
    break
```

Once you have an implementation, run the next cell to recover depth again, but with your new structured light method.

## Cell 71

```python
W, H = motorcycle_scene_large.rgb_ground_truth.shape[:-1]

# Өөрийн зохион байгуулалттай гэрлийг ашиглан гүн газрын зургийг сэргээнэ.

# Хамтдаа 2 функц нь 5 оноо.
z_recovered, depth_animation = recover_depth_map(
    W, H,
    my_structured_light_generator_fn,
    my_decoder_fn,
    motorcycle_scene_large.z_proj_ground_truth,
    motorcycle_scene_large.z_cam_ground_truth,
    motorcycle_scene_large.rgb_ground_truth,
    motorcycle_scene_large.proj_extrinsics,
    motorcycle_scene_large.proj_intrinsics,
    motorcycle_scene_large.cam_extrinsics,
    motorcycle_scene_large.cam_intrinsics,
    plot_skip = 1)

# Хуримтлагдсан гүн газрын зургийн дэвшилтэт анимэйшнийг үзүүл
depth_animation.generate()
depth_animation.anim
```

## Cell 72

```python
# render_scene_with_projected_light функцын кодыг хар
import inspect
print(inspect.getsource(render_scene_with_projected_light))
```

## Cell 73

```python
# map_projector_coord_to_camera_coord: uv_p → uv_c
# Проекторын зарим цэгийг камерын координат руу хөрвүүлж шалга
test_uv_p = torch.tensor([
    [0.0, 0.0],
    [0.0, 296.0],
    [0.0, 592.0],
    [200.0, 0.0],
    [200.0, 296.0],
    [200.0, 592.0],
    [399.0, 0.0],
    [399.0, 296.0],
    [399.0, 592.0],
])

# z_proj-ийн дундаж утга ашиглана
z_mean = motorcycle_scene_large.z_proj_ground_truth[~motorcycle_scene_large.z_proj_ground_truth.isnan()].mean()
test_z = torch.full((9,), z_mean)

uv_c_test, z_c_test = map_projector_coord_to_camera_coord(
    test_uv_p,
    test_z,
    motorcycle_scene_large.proj_extrinsics,
    motorcycle_scene_large.proj_intrinsics,
    motorcycle_scene_large.cam_extrinsics,
    motorcycle_scene_large.cam_intrinsics
)

print("uv_p → uv_c хөрвүүлэлт:")
for i in range(len(test_uv_p)):
    print(f"  proj({test_uv_p[i,0]:.0f}, {test_uv_p[i,1]:.0f}) → cam({uv_c_test[i,0]:.1f}, {uv_c_test[i,1]:.1f})")
```

Сэргээгдсэн гүн газрын зураг, мөн хэдэн гэрлийн зураг ашиглах ёстойгоо харуулсан хэвлэлийн мэдэгдлүүдийг харах боломжтой байх ёстой.

# Pre-Submission Checklist

Доорх эсийг ажиллуулж бүх тестээ давсан эсэхээ шалгаарай.

## Cell 76

```python
# функц нь 0.5 оноо.
check_function("homogenize_points", homogenize_points, [torch.tensor([[0., 0, 0]])], [torch.tensor([[0., 0, 0, 1]])])

# функц нь 0.5 оноо.
check_function("homogenize_vecs", homogenize_vecs, [torch.zeros(1, 4)], [torch.tensor([[0., 0, 0, 0, 0]])])

# функц нь 1 оноо.
check_function("transform_rigid",
               transform_rigid,
               [torch.tensor([[0., 0, 0, 1]]),
                torch.tensor([[0, 0, 0, 1.],
                              [0, 0, 0, 0],
                              [0, 0, 0, 0],
                              [0, 0, 0, 1]])],
               [torch.tensor([[1., 0, 0, 1.]])])

# функц нь 1 оноо.
check_function("transform_world2cam",
               transform_world2cam,
               [torch.tensor([[0., 0., 0., 1.]]),
                torch.tensor([[1., 0., 0., 0.],
                            [0., 1., 0., 5.],
                            [0., 0., 1., 0.],
                            [0., 0., 0., 1.]])],
               [torch.tensor([[0., -5., 0., 1]])])

# функц нь 1 оноо.
check_function("transform_cam2world",
               transform_cam2world,
               [torch.tensor([[0., 0., 0., 1.]]),
                torch.tensor([[1., 0., 0., 0.],
                            [0., 1., 0., 5.],
                            [0., 0., 1., 0.],
                            [0., 0., 0., 1.]])],
               [torch.tensor([[0., 5., 0., 1]])])

# функц нь 2 оноо.
check_function("project", project,
               [torch.tensor([[0., 0., 5, 1]]),
                torch.tensor([[32., 0, 64],
                              [0,  32, 64],
                              [0,   0,  1]])],
               [torch.tensor([[64., 64., 1.]])])

# функц нь 1 оноо.
check_function("rotate_by_theta",
               rotate_by_theta,
               [torch.tensor([[0., 0., 1]]), torch.tensor(90.)],
               [torch.tensor([[-1., 0., 0.]])])

# функц нь 2 оноо.
check_function("unproject",
                unproject,
                [torch.tensor([[0.0, 0.0]], device=device),
                 torch.tensor([5.0], device=device),
                 torch.tensor([[0.5, 0.0, 0.5],
                               [0.0, 0.5, 0.5],
                               [0.0, 0.0, 1.0]], device=device)],
                [torch.tensor([[-5.0000, -5.0000, 5.0000]]).to(device)])

# функц нь 3 оноо.
check_function("map_projector_coord_to_camera_coord",
              map_projector_coord_to_camera_coord,
              [torch.tensor([[1.0, 1.0]], device=device),

               torch.tensor([2.0], device=device),

               torch.tensor([[1., 0., 0., 0. ],
                             [0., -1., 0., 0.],
                             [0., 0., -1., 4.],
                             [0., 0., 0., 1. ]], device=device),

               torch.tensor([[0.5, 0.0, 0.5],
                             [0.0, 0.5, 0.5],
                             [0.0, 0.0, 1.0]], device=device),

               torch.tensor([[1., 0., 0.,  2.],
                             [0., -1., 0., 0.],
                             [0., 0., -1., 4.],
                             [0., 0., 0., 1.]], device=device),

               torch.tensor([[0.5, 0.0, 0.5],
                             [0.0, 0.5, 0.5],
                             [0.0, 0.0, 1.0]], device=device)],

              [torch.tensor([[0.5, 1.0]], device=device),

               torch.tensor([2.0], device=device)])

# функц нь 3 оноо.
check_function("infer_depth_from_matched_coords",
                infer_depth_from_matched_coords,
                [torch.tensor([[1.0, 1.0], [1.0, 0.6]], device=device),

                torch.tensor([[1.0, 0.5], [1.0, 0.5]], device=device),

                torch.tensor([[1., 0., 0.,  0. ],
                              [0., 1., 0., 0.],
                              [0., 0., 1., 4.],
                              [0., 0., 0.,  1. ]], device=device),

                torch.tensor([[0.0, 0.5, 0.5],
                              [0.5, 0.0, 0.5],
                              [0.0, 0.0, 1.0]], device=device),

                torch.tensor([[1., 0., 0.,  -2.],
                              [0., 1., 0., 0.],
                              [0., 0., 1., 4.],
                              [0., 0., 0., 1.]], device=device),

                torch.tensor([[0.0, 0.5, 0.5],
                              [0.5, 0.0, 0.5],
                              [0.0, 0.0, 1.0]], device=device)],

                [torch.tensor([2.0, 10.0], device=device)])


def check_generator_decoder_fns(
      generator_fn,
      decoder_fn,
      scene,
      max_relative_L1_error,
      max_light_image_count,
      min_recovered_fraction):

    W, H = scene.z_cam_ground_truth.shape

    n_light_images = len([image for image in generator_fn(W, H)])
    recovered_depth, _ = recover_depth_map(
                W, H,
                generator_fn,
                decoder_fn,
                scene.z_proj_ground_truth,
                scene.z_cam_ground_truth,
                scene.rgb_ground_truth,
                scene.proj_extrinsics,
                scene.proj_intrinsics,
                scene.cam_extrinsics,
                scene.cam_intrinsics,
                plot_skip = 1)
    print("")

    non_nan_mask = ~recovered_depth.isnan()
    relative_L1_error = (abs(recovered_depth[non_nan_mask] - scene.z_cam_ground_truth[non_nan_mask])
                            / torch.max(scene.z_cam_ground_truth)).mean()
    recovered_fraction = recovered_depth[non_nan_mask].numel() / scene.z_cam_ground_truth.numel()

    correct = True
    if relative_L1_error > max_relative_L1_error:
        print("\033[31m ", f'Expected relative L1 error below {max_relative_L1_error:.5f}. Got: {relative_L1_error:.5f}.', " \033[0m")
        correct = False

    if n_light_images > max_light_image_count:
        print("\033[31m ", f'Expected fewer than {max_light_image_count} projector images. Got: {n_light_images}.', " \033[0m")
        correct = False

    if recovered_fraction < min_recovered_fraction:
        print("\033[31m ", f'Expected atleast {(min_recovered_fraction * 100):.2f}% of depth image to be recovered. Got: {(recovered_fraction * 100):.2f}%.', " \033[0m")
        correct = False

    if correct:
        print("\033[32m ", f'{generator_fn.__name__}/{decoder_fn.__name__}: Your generator-decoder pair works!', " \033[0m")
    else:
        print("\033[31m ", f'{generator_fn.__name__}/{decoder_fn.__name__}: Your generator-decoder does NOT work!', " \033[0m")

from math import sqrt

# функц нь 5 оноо.
check_generator_decoder_fns(
    my_structured_light_generator_fn,
    my_decoder_fn,
    motorcycle_scene_large,
    max_relative_L1_error=0.02,
    max_light_image_count=(4 * sqrt(motorcycle_scene_large.z_cam_ground_truth.numel())),
    min_recovered_fraction=0.8)
```

# Илгээх заавар

1.   "Runtime -> Run all" бүх cell-үүд алдаагүй гүйдэг эсэхийг шалгаарай. Дараа нь хэрэгжүүлэх ёстой байсан бүх зүйлээ хэрэгжүүлсэн гэдэгтээ итгэлтэй байж болно, эсвэл наад зах нь "NotImplementedError-ийг устга.
2.   "File -> Download -> Download `.ipynb`"-ийг ашиглаад `.ipynb`-ийг moodle-д архивлан оруулна уу

