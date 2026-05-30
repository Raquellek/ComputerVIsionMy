# 2026_computer_vision/PythonTutorial.ipynb

Source notebook: [`2026_computer_vision/PythonTutorial.ipynb`](../2026_computer_vision/PythonTutorial.ipynb)

# Python for Computer Vision and Data Science
## Python Сургалт

# Агуулга

Жич: Энэ сургалт нь Python-д туршлагатай оюутнууд **туршлагатай, ерөнхий програмчлал** руу чиглэсэн бөгөөд компьютерийн хараанд бидний ашигладаг зарим сангуудыг үзнэ.


- [Numpy (Numerical Python)](#Numpy)
    - Arrays, Matrices, and Tensors - the *ndarray*
    - Indexing into arrays
    - Elementwise, Matrix math and Broadcasting
    - Other operators
    
- [Matplotlib (Plotting and Visualization)](#Matplotlib)
    - Basic plots
    - Figures
    
- [OpenCV (Computer Vision)](#OpenCV)
    - Reading images
    - Channels, Image Formats, and using images as arrays
    - Showing images
    - Basic image operations - Resize, Color, and more
    - Working with Video

# Эхлэл

## Cell 4

```python
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
```

## Cell 5

```python
# # Colab specific setup
# try:
#   from google.colab import drive

# except Exception:
#   # Local setup
#   rootpath = "."

# else:
#   drive.mount('/content/gdrive')
#   rootpath = '/content/'

```

# Numpy

Numpy нь scalar, array, matrix төрлийн ашигтай функцуудын **_олон_**-ийг хангадаг сан юм. Бид анхан шат руу орно.

**Яагаад тогтмол 'for''loops**-ийн оронд numpy гэж? \

wheel дахин зохион бүтээхгүй байхаас гадна Numpy-ийн ихэнх хэсгийг C++ -д шууд ашигладаг бөгөөд сайн үр дүнтэй тул *маш* хурдан гүйдэг

Одоо numpy импортлъё! Үүнийг 'np' гэж нэрлэх нь заншилтай. Учир нь үүнийг олон удаа ашиглах хэрэгтэй болно.

илүү ихийг: https://numpy.org/doc/stable/reference/index.html

## Cell 7

```python
import numpy as np
```

## Arrays, Matrices, болон Tensors

Numpy-ийн хамгийн чухал примитивуудын нэг бол `np.array` юм. Энэ нь тогтмол хэмжээтэй арр (эсвэл жагсаалт) элементүүдийг илэрхийлдэг.

Python жагсаалтаас ялгаатай нь numpy arrays **ЗААВАЛ ИЖИЛ ТӨРЛИЙН**. Зөвшөөрөгдсөн төрлүүд нь доор байна. Та Python primitives-ээс илүү datatype тус бүр хэр их зай ашигладаг талаар илүү хяналт тавьдаг болохыг анхаарна уу:
- float16, float32, float64 (бутархай)
- int8, int16, int32, int64 (бүхэл)
- uint8, uint16, uint32, uint64 (unsigned, бүхэл)
- bool (булийн)
- complex64, complex128 (Комплекс тоонууд, 2 хөвөгчөөр төлөөлүүлсэн)

Энэ төрлийн бүх зүйл нь `np.float`, `np.int` гэх мэтээр хандаж болох default хэмжээтэй байдаг.

Пайтоны жагсаалтаас багц хийцгээе!

## Cell 10

```python
a = np.array([1, 2, 3])
b = np.array([10, 20, 30])
print("A is %s. B is %s" % (repr(a), repr(b)))
print("Object Type:", type(a))
```

Ямар төрлийн утгатай болохыг харцгаая

## Cell 12

```python
a.dtype
```

`astype` функцийг ашиглан array-ийн casted хувилбарыг авч болно

## Cell 14

```python
a.astype(np.float32)
```

Бидний ашиглаж заншсантай ижил `[]` тэмдэглэлийг ашиглан array-ийн элементүүдэд хандах боломжтой. Тэр ч байтугай сөрөг утгыг ашиглан төгсгөлөөс индексжүүлэлт хийж, таслалт хийж болно.

## Cell 16

```python
print(a[1])
print(b[-1]) # it wraps around!
print(repr(a[0:3:2]))
```

array нь тогтмол хэмжээтэй байдаг болохоор бид түүний хэмжээг `shape` attribute-ыг ашиглан tuple болгон авч болно.

## Cell 18

```python
print(a.shape)
print(b.shape)
```

Бид бас array-ийн элементүүдийг өөрчилж болно. Бид шинэ элементүүдийг нэмж чадахгүй

## Cell 20

```python
a[0] = 100
print(repr(a))
```

`a`, `b`  нь array учраас бид тэдгээрийн хооронд математик үйлдэл хийж чадна! Эдгээр үйл ажиллагаа нь out-of-place (үр дүнг хадгалахын тулд шинэ array бий болно).

## Cell 22

```python
print("Numpy math:")
print(a,"+",b,"=",a + b)

# If they weren't numpy arrays
print("\nVanilla Python List math:")
print(list(a),"+",list(b),"=",list(a) + list(b))
```

Энэ бол бага зэргийн жишээ, гэхдээ бид удахгүй илүү төвөгтэй үйлдлүүдийг numpy arrays гүйцэтгэж болохыг үзнэ

### Хэмжээс нэмэх
Бид мөн матриц өгөгдлийн зөв хэлбэрийг оруулж өгсөнөөр хэмжээс нэмж болно.

## Cell 25

```python
my_matrix = np.array(
    [
        [1, 2, 3],
        [4, 5, 6]
    ]
)
print(repr(my_matrix))
```

## Cell 26

```python
print(my_matrix.shape)
```

Бид тэдгээрийн индекс бүрийг ашиглан матриц элементүүдийг дэс дараатай ашиглах боломжтой. (Бүх хэмжээс нь 0-индексээс эхэлнэ)

## Cell 28

```python
print(my_matrix[0,2]) # 0-р мөр, 2-р баганыг ав. Эдгээр индексүүдийн дараалал нь тус тусын хамгийн их хэлбэртэй нь тохирдог.
```

Мөн өмнөхтэй адил сөрөг индексжүүлэлтийг ашиглаж болно. Матрицаас мөр эсвэл баганыг тасдах нь бидэнд 1d array өгнө!

## Cell 30

```python
# 0-р мөр, сүүлийнхээс бусад бүх баганыг авах
print(repr(my_matrix[0,:-1]))

# 1 ба 2-р багануудыг ав.
print(repr(my_matrix[:, 1:3]))
```

Бид бас үүнийг outer-array байдлаар индексжилт хийж болно.

## Cell 32

```python
# Гадна талын 0-р элементийг авна. Энэ бол 0-р мөр!
print(repr(my_matrix[0]))

# Ижил:
print(repr(my_matrix[0, :]))
```

**ЖИЧ:** Numpy матрицууд ЗААВАЛ тэгш өнцөгт хэлбэртэй байна. Эхний жагсаалт нь 1 элементийг агуулж болох үүрлэсэн Python жагсаалтуудаас ялгаатай бөгөөд хоёр дахь жагсаалт нь 3 элементийг агуулдаг, numpy матрицад бүх эгнээнүүд ижил урттай байх ёстой. Өөрөөр хэлбэл матрицыг "jagged" болгож болохгүй

Матрицууд, болон бусад олон хэмжээст array-уудыг "row-major" форматаар хадгалдаг. Өөрөөр хэлбэл, нэг мөрт хэсгүүд бие биенийхээ хажууд хадгалагддаг.

Тэгэхээр ийм байдлаар бид олон хэмжээст матрицыг нэг л зэргэлдээ array гэж бодож болно. Хэлбэр дүрс нь ердөө л хүний хийсвэрлэл юм. Энэ матрицыг 1d-р багц болгон авъя.

## Cell 35

```python
print(my_matrix.ravel())
```

Тэгэхээр, бид эдгээр 6 элементийг бид хүссэн хэлбэртээ оруулж чадна! Энэ нь олон хэмжээст array үүсгэхэд хэрэгтэй.

## Cell 37

```python
my_reshaped_matrix = my_matrix.reshape((3,2))
my_reshaped_matrix
```

Хэрэв `np.copy` тодорхой ашиглахгүй бол Reshapes болон slices нь өгөгдлийн *views* үүсгэдэг. Өөрөөр хэлбэл, тэд бүгд ижил өгөгдлийг татна! Тэгэхээр, хувьсагчид нь бүгд нэг өгөгдөлд нэр томьёог байдаг болохоор нэг нь өөрчлөгдөх нь бусад бүгдэд нөлөөлөх болно! Энэ нь гүйцэтгэлийг нэмэгдүүлж чадах ч анзаараггүй байдлаас болж өгөгдлөө алдах эрсдэл үүсгэдэг.

## Cell 39

```python
print("Original my_matrix")
print(repr(my_matrix))
print("Original my_reshaped_matrix")
print(repr(my_reshaped_matrix))

# Элементийг өөрчлөх
print("===MAKING A CHANGE===")
my_matrix[0,0] = 100 - my_matrix[0, 0]

print("New my_matrix")
print(repr(my_matrix))
print("New my_reshaped_matrix")
print(repr(my_reshaped_matrix))
```

### Гурав дахь хэмжээс ба түүнээс цааш

Бид 2d матриц хийхийн тулд 1d array дээр хэмжээс нэмэх боломжтой болсон.
Үнэндээ, түүнээс ч олон хэмжээсийг нэмэгдүүлж чадна!
Компьютерийн хараанд бид ихэвчлэн 3 хэмжээст өгөгдлийг ашиглах болно (Өндөр x Өргөн x 3 Өнгө)

3 ба түүнээс дээш хэмжээстэй "матриц"- ыг *Tensor* гэж нэрлэдэг.
2 х 3 х 4 Tensor хийцгээе (2 stacked 3х4 матриц)

## Cell 41

```python
my_tensor = np.array(range(2*3*4)).reshape(2,3,4)
print(my_tensor)
```

Бид ямар ч tensor матрицийг array шиг ашиглаж болно

## Cell 43

```python
# 0-р матрицын ширхэг, тэр матрицын 1-р эгнээ, тэр мөрийн 2-р баганыг авах
print(my_tensor[0,1,2])
```

### Array үүсгэх
Мөн Numpy нь хоосон ndarray үүсгэхэд туслах хэд хэдэн функцуудтэй.

## Cell 45

```python
desired_shape = (2,3)
```

Зарим ашигтай нь:
- zeros: 0-ээр дүүрсэн array-ыг бий болгодог
- ones: олон тооны нэгүүдийг
- full: элементээр дүүргэнэ
- np.random.random: 0-оос 1-ийн хооронд санамсаргүй
- np.random.randn: Санамсаргүй нормал тархалттай
- eye: I-ийн нэрийн матриц (квадрат хэмжээтэй 1 интегер хэрэгтэй)

## Cell 47

```python
print(repr(  np.zeros(desired_shape)          ), end="\n\n")
print(repr(  np.ones(desired_shape)           ), end="\n\n")
print(repr(  np.full(desired_shape, 7)        ), end="\n\n")
print(repr(  np.random.random(desired_shape)  ), end="\n\n")
print(repr(  np.eye(3)                        ), end="\n\n")
```

Тэдгээр нь float32's-ийн стандартаар байдаг ч бид бас бүтээгдсэн array-ийн datatype-г сонгож болно

## Cell 49

```python
np.eye(3, dtype=np.int32)
```

## Array Индексжүүлэлт

Бид олон тооны индексжүүлэлтийг дээр хийсэн. Гэхдээ илүү дэлгэрэнгүй авч үзье

## Cell 52

```python
my_tensor = np.array(range(2*3*4)).reshape(2,3,4).astype(np.int32)
my_tensor
```

### Элементүүдийг авах
Бид индексийг бүрэн тодорхойлсноор элементүүдийг авч чадна

## Cell 54

```python
my_tensor[0,1,2]
```

Хэрэв бид индексийг (дарааллаар) хэсэгчлэн тодорхойлвол, учир нь энэ нь жагсаалтын жагсаалт учраас үндсэндээ бид "rows" (эсвэл матриц, хэрэв tensor-ийн зарим хэсгийг авбал) авах болно

## Cell 56

```python
my_tensor[0]
```

## Cell 57

```python
my_tensor[0, 0]
```

Бид дөрвөлжин хаалт нэмж болно (матрицыг, дараа нь мөр, дараа нь баганыг гэх мэт).

## Cell 59

```python
my_tensor[0][0]
```

Бид мөн стандарт slice тэмдэглэл ашиглаж болно. Мөн бид бүх хэмжээг тодорхой болгох шаардлагагүй

## Cell 61

```python
my_tensor[0, 0:2]
```

### Элементүүдийг тохируулах

Бид индексждэг элементүүдээ тохируулах боломжтой

## Cell 63

```python
my_tensor[0, 0, 0] = 100
my_tensor
```

Бид мөн хэмжээсүүд тохирч байвал индексждэг блок / slices-ийг өөрчлөлт хийж болно!

## Cell 65

```python
# 0-р матрицын slice-ыг авна. 1 ба 2-р эгнээ. Бусад бүх баганыг 0-оос эхлэн авах
my_tensor[0,1:3,0::2]
```

## Cell 66

```python
replacement = (np.eye(2, dtype=np.int32) + 2) * 100
replacement
```

## Cell 67

```python
my_tensor[0, 1:3, 0::2] = replacement
my_tensor
```

### Boolean болон Integer Arrays хоёрыг индекс болгон ашиглах нь

Хэрэв бид tensor-ыг ямар нэг байдлаар сэлгэхийг хүсвэл яах вэ? Энэ нь нарийн slice тэмдэглэлээр илэрхийлэхэд амаргүй.

Бид олон тооны integer ашиглан багц болгон индексжүүлцгээе!

Үүнийг эхлээд цөөн хэдэн зүйл дээр туршиж үзье.

## Cell 69

```python
my_array = np.array(range(5)) * 10 + 3
my_array
```

## Cell 70

```python
# Бид энэ дарааллаар элементүүдийг хүсч байна
array_of_indices = np.array([4,1,3,0,2])
array_of_indices
```

Бүгдээрээ индекс-араараа индексжүүлэлтийг хийж үзэцгээе!

## Cell 72

```python
my_array[array_of_indices]
```

Өгөгдлийн хэлбэр нь index-array-гаар тодорхойлогдоно. Бид үүнийг ашиглан төвөгтэй хэлбэр дүрсийг хийх, элементүүдийг давтах, эсвэл элементүүдийг хасах боломжтой!

## Cell 74

```python
# Сонгох array-г үүсгэх
selector = (np.random.random((3,4)) * len(my_array)).astype(np.int32)
selector
```

## Cell 75

```python
# Одоо эдгээрийг ашиглан анхны багцаас элементүүдийг авах боломжтой!
my_array[selector]
```

Бид мөн оролттой ижил хэмжээтэй boolean arrays (masks) ашиглаж болно, гаралтын нэг хэсгийг авах!

## Cell 77

```python
my_mask = np.array([1, 0, 0, 1, 1], dtype=bool)
my_mask
```

## Cell 78

```python
print("Original")
print(repr(my_array))
print("Masked with",repr(my_mask))
print(repr(my_array[my_mask]))
```

Энэ бол индексжүүлэлт юм. Тиймээс бид бас ийм SET элементүүдийг хийж чадна!

## Cell 80

```python
print(repr(my_array))
replacement = np.array([600, 700, 800])
my_array[my_mask] = replacement
print(repr(my_array))
```

`<` болон `>` операторууд маскаа буцааж өгдөг. Тиймээс эдгээрийг ашиглан анхны array, эсвэл бүр бусад arrays-ийн маскуудыг ашиглаж болно!

## Cell 82

```python
my_array > 20
```

## Cell 83

```python
my_array[my_array > 20]
```

Эдгээр ойлголтууд бүгд олон хэмжээст байдаг.

### Elementwise- болон Matrix Математик

Индексжүүлэх, багц үүсгэх нь амархан байдаг ч Numpy-ийн жинхэнэ хүч нь тэдгээр багцуудыг ашиглан математик хийхэд оршдог.

Математикийн үндсэн операторууд (+, -, -, /, \*, %) нь "elementwise" операторууд гэж үздэг. Тэд элемент тус бүрээр ямар нэг зүйл хийдэг. Ямар операнд хэрэглэдэг вэ гэдэг нь "broadcasting" гэдэг ойлголтоос хамаарна. Практикт - Хэрэв та ижил хэлбэртэй хоёр ndarray-тай бол операторууд нь ndarray бүрийн элементүүдэд хэрэгжих болно. Эс бөгөөс, хэрэв боломжтой бол (жишээ нь, хэмжээ нь урт 1), жижиг ndarray/scalar нь том аррейтай ижил хэмжээтэй байхаар давтана.

## Cell 87

```python
a = np.array(range(10)).reshape(2,5)
b = np.array(range(100,1100,100)).reshape(2,5)
c = np.array(range(5))

print("a =",repr(  a  ))
print("b =",repr(  b  ))
print("c =",repr(  c  ))
```

A болон b-ийн холбогдох элементүүд дээр ажиллах

## Cell 89

```python
a + b
```

## Cell 90

```python
a * b
```

## Cell 91

```python
a + c
```

Бид бас скаларыг операнд болгон ашиглаж болох бөгөөд энэ нь элемент бүрд "broadcast" болно.

## Cell 93

```python
a * 2
```

## Cell 94

```python
b % 3
```

`**` оператор ашиглан array-ийн элементийн зэрэг авч болно

## Cell 96

```python
a ** 2
```

### Matrix Math

Бид бас оролтын хэлбэрийг тооцоолсноор илүү нарийн математик хийж чадна. Жишээ нь, матриц үржүүлэх!

## Cell 98

```python
A = np.array( range(6) ). reshape((3,2))
B = np.array( range(10,16) ). reshape((2,3))

print("A =", repr(A))
print("B =", repr(B))
```

## Cell 99

```python
np.matmul(A, B)
```

Энд бид (3 x 2) матрицыг (3 x 3) хэмжээсээр авахын тулд (2 x 3) матрицаар үржүүлж байна. Матрициудын байрыг сольж үржүүлснээр өөр үр дүн гарган авч чадна.

## Cell 101

```python
np.matmul(B,A)
```

Мөн `@` операторыг матриц үржүүлэхэд ашиглаж болно

## Cell 103

```python
B @ A
```

Бусад хэрэгцээтэй үйлдлүүд:
- Transpose. Үнэндээ ийм юм хийдэг болохоор өмч хөрөнгө байнга байдаг. Транспозыг тооцоолдог ямар ч матрицын `.T`
- Inverse: linalg submodule-д (`numpy.linalg.inv`)

Бусад олон **хэрэгцээтэй** операторууд numpy-д байдаг!

## Cell 105

```python
# Some arbitrary matrix, maybe representing a system of equations
A = np.array([
    [3, 2, 1],
    [4, 8, 2],
    [1, 2, 3]
])
print("shape", A.shape)
print(repr(A))
```

## Cell 106

```python
print("Transpose:\n", repr(A.T))
```

## Cell 107

```python
A_inv = np.linalg.inv(A)
print("Inverse:", repr(A_inv), sep="\n")
```

Бид матрицийг түүний урвуугаар үржүүлснээр нэгж матриц гарган авна гэдгийг мэддэг.

## Cell 109

```python
maybe_identity = np.matmul(A_inv, A)
maybe_identity
```

Бид хөвөгчөөр арифметик хийж байгаа болохоор бидэнд хөвөгч цэгийн жижиг алдаа байдаг. Elementwise `np.round` -ийг ашиглацгаая

## Cell 111

```python
np.round(maybe_identity)
```

### Бусад хэрэгцээтэй функцууд

Other functions in Numpy that are useful:
- sum: Adds all elements of an ndarray, or sums along a given dimension ("axis")
- stack: joins two arrays in a new dimension
- concatenate: joins two arrays in an existing dimension

Хэрэгцээтэй Numpy-ийн бусад функцууд:
- sum: өгөгдсөн хэмжээс ("тэнхлэг") дагуу ndarray-ийн бүх элементүүдийг нэмэх буюу нийлбэрийг олох
- stack: шинэ хэмжээст 2 array нэгдэнэ
- concatenate: одоо байгаа хэмжээст 2 array-д нэгдэнэ

## Cell 114

```python
A = np.array(range(10)).reshape(2,5)
A
```

## Cell 115

```python
print("A's Shape is", A.shape)
col_sum = np.sum(A, axis = 0) # sums along rows
row_sum = np.sum(A, axis = 1) # sums along columns
total_sum = np.sum(A)
print("Row sums (shape: %s) - sum all values on axis 1 (along the column)" % str(row_sum.shape))
print(repr(row_sum))
print("Col sums (shape: %s) - sum all values on axis 0 (along the row)" % str(col_sum.shape))
print(repr(col_sum))
print("Full array sum (scalar)")
print(repr(total_sum))
```

**Stacking Arrays**

## Cell 117

```python
A = np.array((range(10))).reshape(2,5)
B = np.array((range(10,20))).reshape(2,5)
print("A=",repr(A),sep="\n")
print("B=",repr(B),sep="\n")
```

Шинэ хэмжээсээр Stack хийх

## Cell 119

```python
stacked = np.stack([A,B])
print("A shape: %s  ---  B shape: %s  --->  stacked shape: %s" % (A.shape, B.shape, stacked.shape))
stacked
```

**Concatenating arrays** \
Одоо байгаа тэнхлэгийн дагуух конкатенат аррууд 0 (зөвхөн тэнхлэг 0-ийг өөрчлөх, үлдсэн хэмжээс нь ижил байх ёстой)

## Cell 121

```python
catted_vert = np.concatenate([A,B], axis=0)
print("A shape: %s  ---  B shape: %s  ---  catted shape (meow!): %s" % (A.shape, B.shape, catted_vert.shape))
print(catted_vert)
print()
catted_horz = np.concatenate([A,B], axis=1)
print("A shape: %s  ---  B shape: %s  ---  catted shape (meow!): %s" % (A.shape, B.shape, catted_horz.shape))
print(catted_horz)
```

# Matplotlib

Matplotlib нь дүрсэн үзүүлэх сан юм. `matplotlib.pyplot`-ийн систем нь сайн, хэрэглэхэд хялбар.

Илүү ихийг: https://matplotlib.org/stable/index.html

## Cell 123

```python
import matplotlib
import matplotlib.pyplot as plt
```

### Plotting

Энгийн 2d plot хийцгээе

## Cell 125

```python
# Синусойдийн муруй дээрх цэгүүдэд x, y координатуудыг тооцоолох
x = np.arange(0, 3 * np.pi, 0.1)
y = np.sin(x)

# Матплотлиб ашиглан цэгүүдийг дүрслэх
plt.plot(x, y)
plt.show()
```

Бид бага зэрэг нэмэлт хийж олон мөрийг нэг дор хялбархан төлөвлөж, гарчиг, нэр, тэнхлэгийн шошгыг нэмж болно:

## Cell 127

```python
y_sin = np.sin(x)
y_cos = np.cos(x)

plt.plot(x, y_sin)
plt.plot(x, y_cos)
plt.xlabel('x axis label')
plt.ylabel('y axis label')
plt.title('Sine and Cosine')
plt.legend(['Sine', 'Cosine'])
plt.show()
```

### Subplots

Дэд дүрслэл функцийг ашиглан нэг график дээр өөр өөр зүйлсийг дүрсэлж болно.

## Cell 129

```python
# Compute the x and y coordinates for points on sine and cosine curves
x = np.arange(0, 3 * np.pi, 0.1)
y_sin = np.sin(x)
y_cos = np.cos(x)

# Set up a subplot grid that has height 2 and width 1,
# and set the first such subplot as active.
plt.subplot(2, 1, 1)

# Make the first plot
plt.plot(x, y_sin)
plt.title('Sine')

# Set the second subplot as active, and make the second plot.
plt.subplot(2, 1, 2)
plt.scatter(x, y_cos)
plt.title('Cosine')

# Show the figure.
plt.show()
```

# OpenCV

OpenCV нь C++-д суурилсан өргөн хэрэглээтэй компьютерийн харааны сан юм. CV-д зураг боловсруулалтанд зориулсан олон хүчирхэг хэрэгслүүдтэй. Энэ нь бидэнд зураг, видео бичлэг унших, бичих, үзүүлэх, вебкамерын бичлэгийг уншиж харуулах, хоёр зургийн хоорондох түлхүүр цэгийг олох болон түүнээс ч олон зүйлийг олох боломжийг олгодог.

OpenCV нь C++-д бичигдсэн байдаг. Гэсэн хэдий ч, Python сан байдаг бөгөөд эдгээр optimized C++ сангуудыг ашигладаг бөгөөд numpy arrays ашигладаг!

Бид энд зураг, видео бичлэгтэй ажиллах болно. Бид автоматаар татаж авч болно. Харин ямар нэг асуудал гарвал энэ хавтаснаас файлуудыг авч, гараар чирж, доош нь colab-д оруулж болно

OpenCV-г оруулцгаая

## Cell 131

```python
import cv2
```

Эхлээд энэ хэсэгт ашиглах тестийн зураг, видеог авч үзье. Үүний тулд бид `requests` package ашигладаг. URL-уудаас контент авах нь тун энгийн арга юм.

## Cell 133

```python
# Let's download the image and video we'll be using!
import requests

img = requests.get("https://www.dropbox.com/s/8n5v2zp7cuwb0gx/phoenix.jpg?dl=1").content

with open('phoenix.jpg', 'wb') as handler:
    handler.write(img)

vid = requests.get("https://www.dropbox.com/s/f194zeyqbr00cjm/sample_video.mp4?dl=1").content
with open('sample_video.mp4', 'wb') as handler:
    handler.write(vid)
```

Зураг, видео нь таны файл explorer дээр гарч байх ёстой. Хэрэв colab ашиглаж  байгаа бол refresh файлууд дарна.

## Зургыг унших, бичих болон дүрслэх

### Унших

`imread` функцийг ашиглан filepath-аас зургыг уншиж болно.

## Cell 137

```python
phoenix_image = cv2.imread("phoenix.jpg")

# хэрэв зургийг олж чадахгүй бол cv2.imread чимээгүй бүтэлгүйтэж, None-ийг буцаана!

if phoenix_image is None:
  raise Exception("The image was not found! Check that you can see it on colab's file explorer by clicking the files icon.")
```

OpenCV-д зургууд нь numpy arrays гэж төлөөлөгддөг!

## Cell 139

```python
type(phoenix_image), phoenix_image.shape, phoenix_image.dtype
```

### Өнгө, Зургийн форматтай, дүрсийг array болгон ашиглах

Чанарын, Зургийн форматтай, дүрсийг array болгон ашиглах
Өнгөт дүрсийн хэлбэр нь (өндөр, өргөн, BGR өнгө) \
Өндрөөр эхлэх нь бусад сангуудаас өөр хэдий ч, энэ нь OpenCV дүрсийг зургийн "Rows", "Columns" гэж үздэгтэй холбоотой. Зургийн "өндөр" нь эгнээний тоо!

## Cell 141

```python
phoenix_image.shape
```

Пиксел бүрийг 3 утгаар төлөөлүүлж байгаа. (uint8 гэдэг нь 0-255 хооронд байна гэсэн үг)

## Cell 143

```python
phoenix_image[0,0] # Зүүн дээд талаас нь (0,0) байршуулсан пикселийг авах
```

Өнгө дүрс нь "суваг/channel"-уудаас бүрддэг. Бидний гаргаж чадах өнгө бүр нь улаан, ногоон, цэнхэр (эсвэл саарал) ямар нэг хослол юм.

Өөр багц сувгууд байдаг.

Default-ээр өнгө дүрсийг OpenCV-ээр BGR болгон нээдэг. Энэ нь өгөгдсөн пикселийн утгыг "цэнхэр, ногоон, улаан" гэж өгөгдсөн гэсэн үг юм.

Бид 'cv2.cvtColor' функцийг ашиглан ямар өнгөний системд байгаа талаар өөрчилж болно.

## Cell 145

```python
phoenix_image_rgb = cv2.cvtColor(phoenix_image, cv2.COLOR_BGR2RGB)
```

### Зургыг дүрслэх

Хэрэв scripted Python (Jupyter notebook биш) ажиллуулж байгаа бол 'imshow' команд нь дүрсийг харуулах болно. Гэсэн хэдий ч энэ нь jupyter notebook-д ажиллахгүй тул бид оронд нь Matplotlib's 'imshow'-ийг ашиглаж болно. Google Colab дээр `cv2_imshow` функцийг ашиглах боломжтой юм.

## Cell 148

```python
plt.imshow(phoenix_image_rgb)
```


Matplotlib нь зураг нь **RGB** форматтай байна гэж үздэг. OpenCV нь дүрсийг **BGR** форматтай гэж үздэг. Тиймээс бид дүрсийг үзүүлэхээсээ өмнө өнгийн даарллыг хувиргана. Үүнийг хийх функцийг хийцгээе.

## Cell 150

```python
def imshow(image, *args, **kwargs):
    if len(image.shape) == 3:
      # Height, width, channels
      # Assume BGR, do a conversion since
      image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
      # Height, width - must be grayscale
      # convert to RGB, since matplotlib will plot in a weird colormap (instead of black = 0, white = 1)
      image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    # Draw the image
    plt.imshow(image, *args, **kwargs)
    # We'll also disable drawing the axes and tick marks in the plot, since it's actually an image
    plt.axis('off')
    # Make sure it outputs
    plt.show()
```

## Cell 151

```python
imshow(phoenix_image)
```

### Зураг удирдах

#### Өнгөний орон зайг өөрчлөх

OpenCV нь дүрстэй ажиллах хэд хэдэн функцийг хэрэглэнэ. Өнгөний дүрсийг саарал болгон хувиргахын тулд 'cvtColor' функцийг ашиглая. Grayscale зураг гурав дахь хэмжээст байхгүй, харин пиксел бүр luminosity ("whiteness") 0-255 хооронд утгатай байдаг

## Cell 153

```python
phoenix_gray = cv2.cvtColor(phoenix_image, cv2.COLOR_BGR2GRAY)

print("Created BW image of shape",phoenix_gray.shape)
imshow(phoenix_gray)
```

Бас энгийн array хийдэг өмнө үзсэн бүхнээ ашиглаж болно. Саарал phoenix-ийг цэнхэр суваг, улаан болгон багтаасан зураг хийцгээе. Ногоон сувгуудад юу ч байхгүй. (Энэ нь ногоон сувгийг анхны зургаас хасахтай адил биш)

## Cell 155

```python
empty_arr = np.zeros(phoenix_gray.shape, dtype=np.uint8)

# Stack them, making the 3rd axis
magenta_phoenix = np.stack([ phoenix_gray, empty_arr, phoenix_gray, ], axis=2)
print("Created image of shape",magenta_phoenix.shape)
imshow(magenta_phoenix)
```

#### Зургын хэмжээс өөрчлөх

Мөн `resize` ашиглан дүрсүүдийг дахин өөрчилж болно. Үүний тулд гаралтын хэмжээ хэрэгтэй. Эдгээр нь дүрсний хэмжээс гэдгийг анхаараарай. Эдгээр нь дүрсний (өргөн, өндөр), хэлбэр дүрстэй нь андуурахын тулд илэрхийлэгддэг.

## Cell 157

```python
image_height, image_width, image_num_channels = magenta_phoenix.shape
new_height = image_height * 2
new_width = image_width * 3

# Resize it to 3x the width, and 2x the height, so we expect some distortion.
# (To display it in the browser, the image is being scaled down anyway, so resizing it 2 x 2 will not be obvious)

bigger_magenta_phoenix = cv2.resize(magenta_phoenix, (new_width, new_height))
print("Resized to image of shape",bigger_magenta_phoenix.shape)
imshow(bigger_magenta_phoenix)
```

### Зургыг хадгалах

`imwrite` функц нь дүрсийг хадгалах болно. Дөнгөж сая хийсэн зургаа хадгалъя. Дараа нь дахин ашиглах боломжтой болно!

## Cell 160

```python
output_path = "./output_pinkphoenix.png"
cv2.imwrite(output_path, bigger_magenta_phoenix)
```

Бид тэр зургийг файлаас шууд унших боломжтой байх ёстой.

## Cell 162

```python
test_read_output = cv2.imread(output_path)
print("Read file of shape:",test_read_output.shape, "type",test_read_output.dtype)
imshow(test_read_output)
```

### Видео бичлэгтэй ажиллах

Видео бол цуврал зургууд гэсэн үг юм. Бид вэбкамер, IP камер, файлуудаас видео унших `VideoCapture` объектыг ашиглаж болно. Бид үүлэнд ажиллаж байгаа болохоор файлуудыг ашиглах болно.

Бид `VideoWriter` объектыг ашиглан файлд видео бичлэг хийж болно. (Хэрэв local ажиллаж байгаа бол 'cv2.imshow' ашиглан бодит цаг хугацаанд нь үзүүлж болно)

Видеог одоог хүртэл сурсан зүйлсээ ашиглан тасдъя!

## Cell 164

```python
# function to crop a given frame
def crop_frame(frame, crop_size):
  # We're given a frame, either gray or RGB, and a crop-size (w,h)
  crop_w, crop_h = crop_size
  # This is an array! We can slice it
  # Take the first pixels along the height, and along the width
  cropped = frame[:crop_h, :crop_w]
  return cropped

capture = cv2.VideoCapture('sample_video.mp4')

crop_size = (600,400) # w,h
output_path = 'output_cropped.mp4'
# Use the MJPG format
output_format = cv2.VideoWriter_fourcc('M','P','4','V')
output_fps = 30
cropped_output = cv2.VideoWriter(output_path, output_format, output_fps, crop_size)
n = 0

while True:
  successful, next_frame = capture.read()
  if not successful:
    # No more frames to read
    print("Processed %d frames" % n)
    break
  # We have an input frame. Use our function to crop it.
  output_frame = crop_frame(next_frame, crop_size)
  # Write the output frame to the output video
  cropped_output.write(output_frame)
  n += 1
  # Now we have an image! We can process that as we would.

# We have to give up the file at the end.
capture.release()
cropped_output.release()
```

### Видео бичлэгийг үзүүлэх

Харамсалтай нь, Jupyter-д видео үзүүлэх нь нэлээд хэцүү байдаг. Тиймээс файл explorer-оо шалгаарай!

# Даалгавар


## Даалгавар 1

**Ангийн оюутнууд**
CS322-р анги `num_students` сурагчидтай. Суралцагч бүр `num_grades` дүнтэй бөгөөд даалгавар бүрд нэг дүн өгдөг.
Дүнг `(num_students, num_grades)` гэсэн хэлбэртэй, бага зэргийн ndarray-д хадгалдаг. (Мөр бүр нь суралцагч, багана бүр нь даалгавар)

**(a)** дүнгийн хүснэгтийг бүтээхийн тулд зохих хэлбэрийн ndarray үүсгэж, утгуудаар нь `[0, num_students * num_grades]`, зүүн тийш, дараа нь дээдээс доош гэсэн байдлаар бөглөнө.

**(b)** Бид Жюлитэй уулзалт хийдэг. Түүний оюутны индекс `2` байдаг. Ангидаа яаж байгааг нь харахыг хүсч байна. Түүний бүх дүнг агуулсан багцыг авахын тулд ndarray таслан авч (индекс 2) ашигла.

**(c)** Phillip нь PSet 4 (даалгавруудын индекс 4) дүнгээ мэдэхийг хүсч байна. PSet 4-ийн бүх ангийн дүнг гаргаж авахын тулд ndarray slice ашигла.

## Cell 168

```python
num_students = 4
num_assignments = 5

# Write your solution below.
ndarray = np.arange(num_students * num_assignments).reshape((num_students, num_assignments))

jolie_grades = ndarray[2, :]
pset4_grades = ndarray[: , 4]
print("Jolie's grades:", jolie_grades)
print("Problem Set 4 grades:", pset4_grades)
print("ndarray:\n", ndarray)
```

# Даалгавар 2

**Pose Estimation** CS322-р ангийн оюутан ground-breaking позын тооцоолох сүлжээг бий болгосон. Сүлжээний гаралт нь `(num_keypoints, 3)` хэлбэрийн матриц (мөр бүр нь бие дээрх гол цэг, багана нь X,Y,Z) юм. "joint" гэдэг нь хоёр түлхүүр цэгийн хоорондын холбоо бөгөөд хэлбэр `(num_joints, 2)` гэсэн матриц гэж илэрхийлэгддэг, (мөр бүр нь joint, багана нь START_KEYPOINT_INDEX, END_KEYPOINT_INDEX).

**(a)** joint эхлэлийн матриц үүсгэх ба өөр нэг матриц нь joint үе мөчний төгсгөлүүд, хэлбэр тус бүр нь `(num_joints, 3)` болно. Эхлэлийн table нь үе мөч бүрийн эхлэх байрлалыг агуулах ёстой (`position`-ийн дагуу)

**(b)** joint-displacements-ийн матриц үүсгэх, хэлбэр `(num_joints, 3)`. Мөр бүр нь joint төлөөлдөг. Баганууд нь X, Y, Z нь joint эхлэх болон төгсөх цэгүүдийн ялгаанууд байх ёстой `(endX - startX, endY - startY, endZ-startZ)` юм.

**(c)** Эдгээр displacement вектор бүрийн магнитудын (урт) олох. Үр дүнг нь олон урттай `num_joints` хадгална. Зэрэг тооцоолох оператор `**` гэдгийг санаарай.

**(d)** Дурын бичлэгээс позыг тооцоолох сүлжээг ашиглан дүрслэн харуул.

## Cell 170

```python
num_keypoints = 7
num_joints = 5


# All Z's in one plane, but makes it easier to see XYZ vs Start/end
keypoint_positions = np.array(
    [
        [0, 1, 0], #Head
        [0, 0, 0], #Torso
        [1, 0, 0], #Right Arm
        [-1, 0, 0], #Left Arm
        [0, -1, 0], #Lower ,Torso
        [1, -2, 0], #Right Leg
        [-1, -2, 0] #Left Leg
    ]
)

#   O
#  _|_
#   |
#  /\
joints = np.array([
    # Head to torso
    [0, 1],
    # Torso to Right arm
    [1, 2],
    # Torso to Left Arm
    [1, 3],
    # Torso to Lower Torso
    [3, 4],
    # Lower Torso to Right Leg
    [4, 5],
    # Lower Torso to Left Leg
    [4, 6]
])


# Write your solution below.

joint_starts = keypoint_positions[joints[:, 0]]  # (J,3)
joint_ends   = keypoint_positions[joints[:, 1]]  # (J,3)

print("Joint starts:\n", joint_starts)
print("Joint ends:\n", joint_ends)

joint_displacements = joint_ends - joint_starts

print("\n(b) joint_displacements shape:", joint_displacements.shape)
print(joint_displacements)


joint_lengths = np.sqrt(np.sum(joint_displacements**2, axis=1))

print("\n(c) joint_lengths shape:", joint_lengths.shape)
print(joint_lengths)


fig, ax = plt.subplots(figsize=(5, 6))

# keypoints (scatter)
ax.scatter(keypoint_positions[:, 0], keypoint_positions[:, 1])

# keypoint index-үүдийг бичиж өгье
for i, (x, y, z) in enumerate(keypoint_positions):
    ax.text(x + 0.03, y + 0.03, str(i), fontsize=10)

# joints (lines)
for (s, e) in joints:
    xs = [keypoint_positions[s, 0], keypoint_positions[e, 0]]
    ys = [keypoint_positions[s, 1], keypoint_positions[e, 1]]
    ax.plot(xs, ys, linewidth=2)

ax.set_title("Pose Skeleton (XY projection)")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_aspect("equal", adjustable="box")
ax.grid(True)
plt.show()
```

# Даалгавар 3

**Edge detection** phoenix ашиглан түүний ирмэгийг тооцоолох

**(a)** дүрсийг `phoenix.jpg` уншиж. Үүнийг саарал өнгөтэй болгож хургах. \
**(b)** финикс болон `kernel` -ийн конволюцийг тооцоолохын тулд scipy.signal.convolve2d (aliased as `conv2d`)-ийг ашиглана. (0-1-ийн хооронд float32 байгаа эсэхийг шалгаарай). Үр дүнг үзүүлэхийн тулд imshow ашигла. BW зургийг зурахад буюу [0,1] зураг болгон хувиргахын тулд `prep_to_draw` ашигла.

## Cell 172

```python

import numpy as np
import matplotlib.pyplot as plt
import scipy
import scipy.signal
from imageio.v2 import imread

conv2d = scipy.signal.convolve2d  # shorter name

# looks for horizontal edges
horizontal_edge_detector = np.array([[-1, 0, 1]])

box_blur_size = 15
box_blur = np.ones((box_blur_size, box_blur_size)) / (box_blur_size ** 2)

sharpen_kernel = np.array(
    [
        [0, -1, 0],
        [-1, 5, -1],
        [0,  -1, 0]
    ]
)

all_edge_detector = np.array(
    [
        [0, -1, 0],
        [-1, 4, -1],
        [0,  -1, 0]
    ]
)

def prep_to_draw(img):
    """Function which takes in an image and processes it to display it."""
    prepped = img * 255                      # Scale to 0..255
    prepped = np.clip(prepped, 0, 255)       # Clamp
    prepped = prepped.astype(np.uint8)
    return prepped

# =========================
# (a) phoenix.jpg унших -> grayscale -> float32 [0,1]
# =========================
phoenix = imread("phoenix.jpg")  # RGB/RGBA эсвэл grayscale байж болно

# grayscale
if phoenix.ndim == 3:
    phoenix_rgb = phoenix[..., :3]  # RGBA бол A-г хаяна
    gray = (0.299 * phoenix_rgb[..., 0] +
            0.587 * phoenix_rgb[..., 1] +
            0.114 * phoenix_rgb[..., 2])
else:
    gray = phoenix.copy()

gray = gray.astype(np.float32)

# normalize to [0,1] (ихэнх jpeg нь 0..255 байдаг)
if gray.max() > 1.0:
    gray = gray / 255.0

gray = np.clip(gray, 0.0, 1.0).astype(np.float32)

print("gray dtype:", gray.dtype, "min/max:", float(gray.min()), float(gray.max()))

plt.figure(figsize=(6, 6))
plt.title("(a) Phoenix grayscale (float32 [0,1])")
plt.imshow(prep_to_draw(gray), cmap="gray")  # prep_to_draw -> uint8 [0..255]
plt.axis("off")
plt.show()

# =========================
# (b) conv2d ашиглан kernel-үүдээр convolution хийх
# =========================
# NOTE: conv2d нь default-аар kernel-ийг "flip" хийнэ (жинхэнэ convolution).
# Ихэнх edge detector дээр correlation vs convolution ялгаа нь зөвхөн sign-ийг эргүүлдэг.
# mode="same" -> хэмжээ хэвээр, boundary="symm" -> ирмэг дээр зөөлөн ажиллана.

out_horizontal = conv2d(gray, horizontal_edge_detector, mode="same", boundary="symm")
out_blur       = conv2d(gray, box_blur,                 mode="same", boundary="symm")
out_sharp      = conv2d(gray, sharpen_kernel,           mode="same", boundary="symm")
out_all_edges  = conv2d(gray, all_edge_detector,        mode="same", boundary="symm")

# Зурахад [0,1] болгох жижиг normalize (prep_to_draw нь [0,1] гэж үзээд *255 хийдэг тул)
def to_01(img):
    img = img.astype(np.float32)
    mn, mx = img.min(), img.max()
    if mx - mn < 1e-8:
        return np.zeros_like(img, dtype=np.float32)
    return (img - mn) / (mx - mn)

plt.figure(figsize=(14, 10))

plt.subplot(2, 2, 1)
plt.title("Horizontal edges (normalized)")
plt.imshow(prep_to_draw(to_01(out_horizontal)), cmap="gray")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.title("Box blur (normalized)")
plt.imshow(prep_to_draw(to_01(out_blur)), cmap="gray")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.title("Sharpen (normalized)")
plt.imshow(prep_to_draw(to_01(out_sharp)), cmap="gray")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.title("All edges (normalized)")
plt.imshow(prep_to_draw(to_01(out_all_edges)), cmap="gray")
plt.axis("off")

plt.tight_layout()
plt.show()
```

