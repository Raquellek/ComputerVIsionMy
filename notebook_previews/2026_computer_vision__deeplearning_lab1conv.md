# 2026_computer_vision/deeplearning_lab1conv.ipynb

Source notebook: [`2026_computer_vision/deeplearning_lab1conv.ipynb`](../2026_computer_vision/deeplearning_lab1conv.ipynb)

# Шугаман давхрага

Сэргээн санах CS308. Дараах шугаман давхрагын объектыг гүйцээн бичнэ үү.

## Cell 2

```python
import tensorflow as tf
import numpy as np

fac = 5
Mnist = tf.keras.datasets.mnist

class Linear_Layer:
    def __init__(self, in_dim, out_dim, alpha=0.01, Theta=None, bias=None):
        self.alpha = alpha
        if Theta is None:
            self.Theta = np.random.randn(in_dim, out_dim) / fac
        else:
            self.Theta = Theta
        if bias is None:
            self.bias = np.random.randn(out_dim) / fac
        else:
            self.bias = bias

    def forward_pass(self, X):
        self.X = X
        self.z = np.dot(X, self.Theta) + self.bias
        return self.z

    def backprop(self, grad_previous):
       t = self.X.shape[0]
       self.grad = np.dot(self.X.T, grad_previous) / t
       self.grad_bias = np.sum(grad_previous, axis=0) / t
       self.grad_a = np.dot(grad_previous, self.Theta.T)

       return self.grad_a

    def applying_sgd(self):
        self.Theta = self.Theta - (self.alpha * self.grad)
        self.bias = self.bias - (self.alpha * self.grad_bias)
```

# Convolution

Convolutional Neural Networks нь өмнөх хичээлд үзсэн энгийн мэдрэлийн сүлжээнүүдтэй төстэй юм. Эдгээр нь суралцах боломжтой жин, биас бүхий нейронуудаас бүрддэг. Нейрон бүр зарим оролтыг хүлээн авч, цэгийн үржвэр хийж, дурын шугаман бус байдлаар ажилладаг. Сүлжээ нь нэг онооны функцийн уламжлалаар авсан алдаанаас суралцсаар байна. Оролтонд байгаа raw image pixels-ээс нөгөө гаралтанд байгаа ангийн оноо хүртэл урттай байна. Мөн сүүлийн (бүрэн холбогдсон) давхарга дээр (жишээ нь SVM/Softmax) гэх мэт алдагдал функцтэй байгаа бөгөөд тогтмол Neural Networks-ийг сурахад зориулан сүлжээний кодыг бичих нь энэхүү лабораторийн ажилын зорилго.

Тэгвэл ямар өөрчлөлт гардаг вэ? ConvNet архитектурууд нь оролтууд нь зураг гэсэн тодорхой таамаглалыг гаргадаг бөгөөд энэ нь бидэнд тодорхой шинж чанаруудыг архитектурт кодлох боломжийг олгодог. Дараа нь эдгээр нь шууд чиглэлийн функцийг хэрэгжүүлэхэд илүү үр дүнтэй болгож, сүлжээн дэх параметрүүдийн хэмжээг маш ихээр багасгадаг. Тиймээг үүнийг онцлог шинжийг ялгагч гэж нэрлэх нь бас бий. Feature extractor.

CS308 Эргэн санахад: Мэдрэлийн сүлжээ Neural Network нь оролт (нэг вектор) хүлээн авч, хэд хэдэн нуугдмал давхаргуудаар дамжуулан хувиргадаг. Нуугдмал давхарга бүр нь нейронуудын багцаас бүтдэг. Өмнөх давхарга дахь нейрон бүр нь бүх нейронтой бүрэн холбогдсон байдаг үүнийг өөрөөр шугаман давхрага гэж нэрлэдэг. Мөн нэг давхарга дахь нейронууд бүрэн бие даасан байдлаар ажилладаг бөгөөд ямар нэгэн холболтыг хуваалцдаггүй. Хамгийн сүүлд бүрэн холбогдсон давхаргыг "өгөгдлийн давхарга", өөрөөр ангилагч гэж нэрлэдэг бөгөөд ангилалын нөхцөлд энэ нь ангийн оноог илэрхийлдэг.

Тогтмол мэдрэлийн сүлжээ нь бүрэн дүрс том хэмжээний зураг боловсруулахад их хэмжээний параметр, тооцооллын хүндрэл гэх мэт учир дутагдалтай болохоор амьдралд сайн хэмждэггүй. CIFAR-10-т зураг нь зөвхөн 32х32х3 хэмжээтэй (32 өргөн, 32 өндөр, 3 өнгөт суваг) байдаг. Тиймээс мэдрэлийн сүлжээний эхний нуугдмал давхаргад ганц бүрэн холбогдсон нейрон нь 32\*32\*3 = 3072 оролт нь жинтэй байна. Энэ хэмжээг зохицуулах боломжтой мэт боловч бүрэн холбогдсон энэ сүлжээ нь илүү том дүрсүүдэд одоогын технологийн шийдэл боломжгүй болох нь тодорхой. Жишээ нь: илүү том хэмжээтэй зураг, 200x200x3, 200\*200\*3 = 120,000 жинтэй нейронууд руу хөтөлнө. Түүнээс гадна, бид хэд хэдэн ийм нейронтой давхрагатай болсоноор сайн загвар олж авах нь гарцаагүй. Тиймээс параметрүүд экспонциалаар нэмэгдэх болно!

3D хэмжээний нейронууд. Convolutional Neural Network-ийн оролт нь дүрсүүдээс бүрдэж, архитектурыг илүү ухаалаг аргаар хязгаарладаг гэдгээрээ давуу талтай. Ялангуяа тогтмол нейроны сүлжээнүүдийн ялгаатай нь ConvNet-ийн давхарга нь өргөн, өндөр, гүн гэсэн 3 хэмжээст нейронуудыг зохион байгуулсан байдаг. (Энд гүн гэдэг үг нь сүлжээнд нийт давхаргын тоог хэлж байна) Жишээ нь: CIFAR-10 дахь оролтын зураг нь идэвхижүүлэлтийн оролтын хэмжээ бөгөөд багтаамж нь 32х32х3 (өргөн, өндөр, гүн) хэмжээстэй байна. Бидний удахгүй харах болно. Давхарга дахь нейронууд нь бүх нейронуудыг бүрэн холбох маягаар биш харин түүнээс өмнө зөвхөн давхаргын жижиг хэсэгтэй холбогдоно. Түүнээс гадна, CIFAR-10-ийн эцсийн гаралтын давхарга нь 1x1x10 хэмжээтэй байх болно. Учир нь ConvNet архитектурын төгсгөлөөр бид бүрэн зургийг гүнзгий хэмжээсээр зохион байгуулсан нэг вектор болгон багасгах болно.

![Alt Text](https://cs231n.github.io/assets/nn1/neural_net2.jpeg)

![Alt Text](https://cs231n.github.io/assets/cnn/cnn.jpeg)

Бидний дээр өгүүлсэнчлэн энгийн ConvNet нь давхаргын дараалал бөгөөд ConvNet-ийн давхарга бүр нь ялгаатай функцээр дамжуулан нэг хэмжээний идэвхжүүлэлтийг нөгөөд хувиргадаг. Бид ConvNet архитектурыг бүтээхийн тулд үндсэн гурван төрлийн давхаргыг ашигладаг: Convolutional Layer, Pooling Layer, FC layer (CS308 Neural Network гэх мэт ангилагч давхрагууд). Бид эдгээр давхруудыг ашиглан ConvNet архитектурыг бий болгох болно.

Загвар бүтээх арга барил: Бид доорх дэлгэрэнгүй мэдээллийг авч үзнэ, гэхдээ CIFAR-10 ангилалын энгийн ConvNet нь архитектуртай байж болно [INPUT - CONV - RELU - POOL - FC].

Дэлгэрэнгүй:
- INPUT [32x32x3] нь зургийн түүхий пикселийн утгийг авах бөгөөд энэ тохиолдолд өргөн 32, өндөр 32, гурван өнгөт сувагтай R,G,B гэсэн гурван өнгөний сувагтай дүрсийг өгнө.

- CONV давхарга нь оролт дахь нейронуудын гаралтыг тооцоолно. Тус бүр нь тэдний жин болон оролтын хэмжээнд холбогдсон жижиг бүс нутгийн хооронд цэг үржвэр тооцоолно. Энэ нь 12 шүүлтүүр ашиглахаар шийдсэн бол [32x32x12] зэрэг хэмжээний гаралт гаргана.

- RELU давхарга нь 0-д орох max(0,x) thresholding зэрэг элементийн идэвхижүүлэлтийн функцийг хэрэгжүүлнэ. Энэ нь тухайн оролтын хэмжээг өөрчлөхгүй орхидог ([32х32х12]).

- POOL давхарга нь орон зайн хэмжээс (өргөн, өндөр) дагуу доошлуулах процессыг хэрэгжүүлнэ. Үүний үр дүнд [16x16x12] гэх мэт хэмжээстэй болно.

- FC (өөрөөр хэлбэл бүрэн холбогдсон) давхарга нь хичээлийн оноог тооцоолно. Үүний үр дүнд хэмжээ нь [1x1x10] болно. Энд 10 тоо тус бүр нь CIFAR-10 гэсэн 10 ангилалын дунд зэрэг ангиллын оноотой дүйцэхүйц байна. Жирийн мэдрэлийн сүлжээнүүд болон нэрний утгад байгаа шиг энэ давхарга дахь нейрон бүр өмнөх боть дахь бүх тоонуудтай холбогдоно.

Ийнхүү ConvNets нь анхны зургийн давхаргыг анхны пикселийн утгаасс давхар өөрчилж, эцсийн ангийн оноог авдаг. Зарим давхаргын параметрүүд байдаг бол зарим нь байдаггүй. Ялангуяа, CONV/FC давхарга нь оролтын багтаамжийн идэвхжүүлэлтийн функц төдийгүй параметрүүдийн (нейронуудын жин, биас) функц болох хувирлуудыг гүйцэтгэдэг. Нөгөө талаас RELU/POOL давхарга нь тогтсон функцийг хэрэгжүүлнэ. CONV/FC давхарга дахь параметрүүдийг градиент доош нь сургах болно. Ингэснээр анги нь ConvNet-ийн тооцоолдог оноо нь дүрс бүрт зориулсан сургалтын багцын шошгуудтай нийцнэ.

0-padding ашиглах. Зүүн талд байгаа дээрх жишээнд оролтын хэмжээ 5 байсан ба гаралтын хэмжээ нь тэнцүү байсныг анхаараарай: мөн 5. Энэ нь үр дүнгээ өгсөн. Учир нь бидний хүлээн авах талбай 3 байсан бөгөөд бид 1-ийн нөлөөг ашигласан юм. Хэрэв 0-пад хэрэглэхгүй байсан бол гаралтын хэмжээ нь ердөө 3-ын орон зайн хэмжээтэй байх байсан. Учир нь анхны оролтоор ийм олон нейрон "тохирох" байсан. Ерөнхийдөө 0 padding-ийг P=(F−1)/2 байхаар тохируулна. Энэ үед stride нь S=1 бөгөөд оролтын хэмжээ болон гаралтын хэмжээ нь ижил хэмжээтэй байх болно. Энэ аргаар 0-padding ашиглах нь маш түгээмэл байдаг.

Алхам алхааг хязгаарлана. Орон зайн зохион байгуулалт гиперпараметрүүд харилцан хязгаарлалттай байдгийг дахин анхаараарай. Жишээлбэл оролт нь W=10 хэмжээтэй бол ямар ч zero-padding-ийг ашигладаггүй P=0, мөн шүүлтүүрийн хэмжээ нь F=3, тэгээд stride S=2-ыг ашиглах боломжгүй болно. Учир нь $$(W−F+2P)/S+1=(10−3+0)/2+1=4.5$$ , өөрөөр хэлбэл интеграцч биш юм. Энэ нь нейронууд нь интеграцийн хөндлөн гулд нямбай, тэгш бус "тохирохгүй" гэдгийг илтгэнэ. Тиймээс гиперпараметрийн энэ тохиргоог хүчингүй гэж үздэг бөгөөд ConvNet номын сан нь үүнийг тохируулахын тулд бусад нь онцгой эсвэл 0 хавтанг шидэж болно, эсвэл тохируулахын тулд оролтыг хурааж болно, эсвэл ямар нэгэн зүйл. ConvNet архитектурын хэсгээс харахад, ConvNets-ийг зохих ёсоор томруулна. Ингэснээр бүх хэмжээс "ажиллах" нь жинхэнэ толгой өвдөх болно. Энэ нь 0-padding болон зарим дизайны удирдамжийг ашиглах нь ихээхэн хөнгөвчилнө.

Бодит ертөнцийн жишээ. 2012 онд ImageNet challenge-д түрүүлсэн Krizhevsky et al. архитектур нь хэмжээ дүрсийг хүлээн зөвшөөрсөн [227x227x3]. Эхний Convolutional Layer дээр хүлээн авах талбайн хэмжээ F=11, stride S=4and no zero padding P=0 нейронуудыг ашигласан. (227 - 11)/4 + 1 = 55-аас хойш, Конв давхарга нь К=96-ийн гүнтэй байсан тул Конв давхаргын гаралтын хэмжээ хэмжээ нь [55x5x96]. Энэ ботийн 55\*55\*96 нейрон тус бүр нь оролтын хэмжээнд [11x11x3] хэмжээтэй бүсэд холбогдсон байна. Түүнээс гадна, гүн багана бүрийн 96 нейронууд бүгд оролтын ижил [11x11x3] бүсэд холбогдсон байдаг ч мэдээж өөр өөр жинтэй байдаг. Зугаа цэнгэлийн хувьд, хэрэв та жинхэнэ цаасыг уншвал оролтын дүрсүүд 224х224 байсан гэж мэдэгдэж байна. Энэ нь гарцаагүй буруу юм. Учир нь (224 - 11)/4 + 1 нь интегер биш гэдэг нь тодорхой. Энэ нь ConvNets-ийн түүхэн дэх олон хүнийг будлиулсан бөгөөд юу болсныг бараг мэддэггүй. Миний өөрийн хамгийн сайн таамаглал бол Алекс судалгаан дээр дурдаагүй 3 нэмэлт пикселийн нөлөөг ашигласан явдал юм.


Параметр хуваалцах. Параметр хуваалцах схемийг Convolutional Layers-д параметрүүдийн тоог хянахад ашигладаг. Дээрх бодит ертөнцийн жишээг ашиглан бид анхны Conv Layer-д 55\*55\*96 = 290,400 нейронууд байгаа бөгөөд тус бүр нь 11\*11\*3 = 363 жин, 1 биастай гэж харж байна. Энэ нь хамтдаа зөвхөн ConvNet-ийн эхний давхарга дээр 290400 \* 364 = 105,705,600 параметрүүдийг нэмдэг. Энэ тоо маш өндөр байгаа нь тодорхой.

Бид нэг үндэслэлтэй таамаглал дэвшүүлснээр параметрүүдийн тоог эрс багасгаж чадна гэдэг нь харагдаж байна. Хэрэв нэг онцлог нь ямар нэг орон зайн байрлалаар (x,y) тооцоолоход ашигтай бол өөр байрлалаар (x2,y2) тооцоолох нь бас ашигтай байх ёстой. Өөрөөр хэлбэл, нэг 2 хэмжээст гүнийг гүн хальс гэж (жишээ нь: хэмжээ нь [55х5х96] 96 гүн ширхэгтэй, тус бүр нь [55х55] хэмжээтэй) гэсэн үг юм. Бид гүн ширхэг бүрийн нейронуудыг ижил жин, тал тохой ашиглахыг хязгаарлах гэж байна. Энэ параметр хуваалцах схемээр бидний жишээн дэх анхны Conv Layer одоо ердөө 96 өвөрмөц багц жинтэй байх (нэг нь гүн ширхэг бүрт), нийт 96\*11\*11\*3 = 34,848 өвөрмөц жин буюу 34,944 параметр (+96 biases) байх болно. Үүнээс гадна, бүх 55*55 нейронууд нь одоо нэг параметрүүдийг ашиглах болно. Практикт backpropagation үед чанга яригч бүр градиентыг жиндээ тооцоолно. Харин эдгээр градиентууд нь гүн хэсэг бүрт нэмж, зөвхөн нэг ширхэг жинг шинэчлэх болно.


Хэрэв нэг гүн хэсэг дэх бүх нейронууд ижил жингийн векторыг ашиглаж байгаа бол КОНВ-ийн давхаргын урагшлах дамжуулалтыг оролтын хэмжээ бүхий нейронын жингийн цуваа болгон тооцоолж болно гэдгийг анхаараарай (тиймээс нэр: Convolutional Layer). Тийм ч учраас жин багцуудыг шүүлтүүр (эсвэл кернель) гэж нэрлэх нь түгээмэл байдаг. Энэ нь оролттой нийлэгждэг.

![Alt Text](https://cs231n.github.io/assets/cnn/weights.jpeg)

Крижевскийн et al-ийн сурсан жишээ шүүлтүүрүүд. Энд үзүүлсэн 96 ширхэг шүүлтүүр тус бүр нь хэмжээ нь [11x11x3] бөгөөд тус бүр нь нэг гүн ширхэгт 55\*55 нейронууд хуваалцдаг. Параметрийг хуваалцах таамаглал харьцангуй үндэслэлтэй гэдгийг анхаараарай. Хэрэв зургийн аль нэг газарт хөндлөн ирмэгийг илрүүлэх нь чухал юм бол энэ нь өөр ямар нэг газарт ч мөн мэдрэмтгий байх ёстой. Учир нь дүрсүүдийн орчуулгын инварит бүтэцтэй холбоотойгоор. Тиймээс Conv давхаргын гаралтын хэмжээн дэх 55*55 ялгаатай байрлал бүрт хөндлөн ирмэгийг илрүүлэхийн тулд дахин сурах шаардлагагүй.


![Alt Text](https://cdn-media-1.freecodecamp.org/images/gb08-2i83P5wPzs3SL-vosNb6Iur5kb5ZH43)

Backpropagation. Конволюцийн процессийн (өгөгдөл болон жингийн аль алиных нь хувьд) буцах урсгал нь мөн л конволюц (гэхдээ орон зайгаар эргэдэг шүүлтүүртэй) юм. Энэ нь 1 хэмжээст тохиолдолд 1 хэмжээстийг 1-ийн жишээгээр авахад хялбар байдаг.

1х1-ийн конволюц. Үүнээс гадна хэд хэдэн судалгаанд 1x1 конволюцийг ашигласан. Зарим хүмүүс эхлээд 1x1 конволютыг ялангуяа дохио боловсруулалтаас ирсэн үед харахдаа эргэлзэж тээнэгэлздэг. Ер нь сигнал нь 2 хэмжээст тул 1x1 конволют нь утгагүй (энэ нь зүгээр л цэгийн хэмжүүр). Гэсэн хэдий ч ConvNets-д энэ нь тийм биш юм. Учир нь бид 3 хэмжээст хэмжээнээс илүү ажилладаг гэдгийг санах ёстой бөгөөд шүүлтүүрүүд нь оролтын хэмжээг үргэлж бүрэн гүнзгийгээр сунгадаг. Жишээлбэл, оролт нь [32х32x3] байвал 1x1 конволют хийх нь 3 хэмжээст цэгийн бүтээгдэхүүн (оролтын гүн нь 3 сувагтай тул) үр дүнтэй байх болно.

Dilated convolutions. Саяхны нэгэн ололт (жишээ нь Fisher Yu, Vladlen Koltun судалгааг харна уу) нь dilation хэмээх CONV давхаргад дахиад нэг гиперпараметерийг танилцуулах явдал юм. Одоогоор бид зөвхөн contiguous байгаа CONV шүүлтүүрийн талаар ярилцсан. Гэсэн хэдий ч, dilation гэж нэрлэгдэх эс бүрийн хооронд зайтай шүүлтүүртэй байх боломжтой. Жишээ нь нэг хэмжээст 3 хэмжээтэй шүүлтүүр w нь оролт x-ийн дээр тооцоолно: $$ w[0]*x[0] + w[1]*x[1] + w[2]*x[2] $$ . Энэ бол 0-ийн дилаци юм. 1-р дилацийн хувьд шүүлтүүр нь оронд нь $$ w[0]*x[0] + w[1]*x[2] + w[2]*x[4] $$ -ийг тооцоолно; Өөрөөр хэлбэл хэрэглээний хооронд 1-ийн ялгаа байдаг. Энэ нь 0-дипляцтай шүүлтүүртэй хослуулан ашиглах зарим тохиргоонуудад маш их ашиг тустай байж болно. Учир нь энэ нь оролтуудаар орон зайн мэдээллийг илүү хатуугаар цөөн давхаргатай нэгтгэх боломжийг олгодог. Жишээ нь, хэрэв та хоёр 3x3 CONV давхаргыг бие биенийхээ дээр давхарлах юм бол 2-р давхарга дээрх нейронууд нь оролтын 5х5 патчын функц гэдгийг өөртөө итгүүлж болно (бид эдгээр нейронуудын үр дүнтэй хүлээн авах талбар нь 5x5 гэж хэлэх болно). Хэрэв бид dilation конволюцийг ашиглавал энэ үр дүнтэй хүлээн авах талбар илүү хурдан сурах болно.

## Cell 10

```python
class ConvLayer:
    def __init__(self, filter_dim = 3, num_kern=8, stride = 1, pad = 0, alpha=0.01):
        self.filter_dim = filter_dim
        self.stride = stride
        self.pad = pad
        self.alpha = alpha
        self.num_kernels = num_kern
        self.W = None
        self.b = None

    def _init_params(self, in_channels):
        scale = np.sqrt(1.0 / (in_channels * self.filter_dim * self.filter_dim))
        self.W = np.random.randn(self.num_kernels, in_channels, self.filter_dim, self.filter_dim) * scale
        self.b = np.zeros(self.num_kernels)

    def convolving(self, X, fil, dimen_x, dimen_y):
        z = np.zeros((dimen_x, dimen_y))
        F = fil.shape[0]
        for i in range(dimen_x):
            for ii in range(dimen_y):
                temp = X[i*self.stride:i*self.stride+self.filter_dim,
         ii*self.stride:ii*self.stride+self.filter_dim] * fil
                z[i,ii] = temp.sum()
        return z

    def forward_pass(self, X):
        self.X = X
        N, C, H, W = X.shape
        if self.W is None:
            self._init_params(C)
        if self.pad > 0:
            Xp = np.pad(X, ((0, 0), (0, 0), (self.pad, self.pad), (self.pad, self.pad)), mode='constant')
        else:
            Xp = X
        self.Xp = Xp
        H_out = (Xp.shape[2] - self.filter_dim) // self.stride + 1
        W_out = (Xp.shape[3] - self.filter_dim) // self.stride + 1
        out = np.zeros((N, self.num_kernels, H_out, W_out))

        for n in range(N):
            for k in range(self.num_kernels):
                for i in range(H_out):
                    hs = i * self.stride
                    for j in range(W_out):
                        ws = j * self.stride
                        region = Xp[n, :, hs:hs + self.filter_dim, ws:ws + self.filter_dim]
                        out[n, k, i, j] = np.sum(region * self.W[k]) + self.b[k]

        self.z = out
        return out

    def backprop(self, grad_z):
        N, K, H_out, W_out = grad_z.shape
        _, C, H_pad, W_pad = self.Xp.shape

        dXp = np.zeros_like(self.Xp)
        dW = np.zeros_like(self.W)
        db = np.zeros_like(self.b)

        for n in range(N):
            for k in range(K):
                for i in range(H_out):
                    hs = i * self.stride
                    for j in range(W_out):
                        ws = j * self.stride
                        g = grad_z[n, k, i, j]
                        region = self.Xp[n, :, hs:hs + self.filter_dim, ws:ws + self.filter_dim]

                        dXp[n, :, hs:hs + self.filter_dim, ws:ws + self.filter_dim] += self.W[k] * g
                        dW[k] += region * g
                        db[k] += g

        if self.pad > 0:
            dX = dXp[:, :, self.pad:H_pad - self.pad, self.pad:W_pad - self.pad]
        else:
            dX = dXp

        self.grad_filter = dW / N
        self.grad_bias = db / N
        return dX

    def applying_sgd(self):
        self.W -= self.alpha * self.grad_filter
        self.b -= self.alpha * self.grad_bias

    def change_alpha(self):
        self.alpha = self.alpha / 10

```

## Даалгавар

1. Кодыг гүйцээн ажиллуулах
2. Олон кернэл дээр ажилладаг болгох

## Pooling давхрага
![Alt Text](https://miro.medium.com/v2/resize:fit:720/format:webp/1*fXxDBsJ96FKEtMOa9vNgjA.gif)


ConvNet архитектурт дараалсан Conv давхаргуудын хооронд pooling давхаргыг үе үе оруулах нь түгээмэл байдаг. Түүний функц нь сүлжээн дэх параметр, тооцооллын хэмжээг багасгахын тулд төлөөллийн орон зайн хэмжээг аажмаар багасгах, улмаар тооцооллыг хянах явдал юм. Pooling Layer нь оролтын гүн ширхэг бүр дээр бие даан ажиллаж, MAX-ийн үйл ажиллагааг ашиглан орон зайгаар дахин хийдэг. Хамгийн түгээмэл хэлбэр нь 2х2 хэмжээтэй шүүлтүүртэй Pool давхарга юм. Оролтод орсон гүн хэсэг бүрийг 2-оор нь өргөн, өндрийн аль алинаар нь 2-оор доош буулгаж, идэвхжүүлэлтийн 75%-ийг хаядаг. Энэ тохиолдолд MAX-ийн process бүр нь 4 тооноос дээш (ямар нэг гүнзгий хэсэгт 2x2 бүс) дээд утгыг авах болно. Энд гүн хэмжээс нь өөрчлөгдөөгүй хэвээр байна. Ерөнхийдөө:
-	W1×H1×D1 хэмжээтэй томъёог хүлээн зөвшөөрч байна
-	Хоёр гиперпараметр шаардлагатай:
-	тэдний орон зайн хэмжээ F,
-   S-ийн алхаа,
-	W2×H2×D2 хэмжээтэй хэмжээс гаргадаг. Хаана:
-	W2=(W1−F)/S+1
-	H2=(H1−F)/S+1
-	D2=D1
-	Оролтын тогтмол функцийг тооцоолсноос хойш 0 параметрүүдийг гаргадаг
Pooling layers-ийн хувьд оролтыг zero-padding ашиглан pad хийх нь түгээмэл биш юм. Практикт олдсон max pooling давхаргын хоёр л нийтлэг харагддаг хувьсал байдаг гэдгийг анхаарах нь зүйтэй. Үүнд: F=3,S=2 (мөн давхар усан сан гэж нэрлэдэг), мөн илүү түгээмэл F=2, S=2-той Pool-ийн давхарга. Илүү том хүлээн авах талбайтай Pool хэт хөнөөлтэй.

## Cell 13

```python
class Pooling:
    def __init__(self, pool_dim=2, stride=2):
        self.pool_dim = pool_dim
        self.stride = stride

    def forward_pass(self, data):
        self.data = data
        N, C, H, W = data.shape
        H_out = (H - self.pool_dim) // self.stride + 1
        W_out = (W - self.pool_dim) // self.stride + 1
        out = np.zeros((N, C, H_out, W_out))

        for n in range(N):
            for c in range(C):
                for i in range(H_out):
                    for j in range(W_out):
                        out[n, c, i, j] = np.max(data[n, c, i*self.stride:i*self.stride+self.pool_dim, j*self.stride:j*self.stride+self.pool_dim])
        return out


    def backprop(self, grad_out):
        N, C, H_out, W_out = grad_out.shape
        grad_in = np.zeros_like(self.data)

        for n in range(N):
            for c in range(C):
                for i in range(H_out):
                    for j in range(W_out):
                        pool_region = self.data[n, c, i*self.stride:i*self.stride+self.pool_dim, j*self.stride:j*self.stride+self.pool_dim]
                        max_val = np.max(pool_region)
                        grad_in[n, c, i*self.stride:i*self.stride+self.pool_dim, j*self.stride:j*self.stride+self.pool_dim] += (pool_region == max_val) * grad_out[n, c, i, j]
        return grad_in


    def applying_sgd(self):
        pass
```

## Softmax

Шууд чиглэл


![Alt Text](https://e2eml.school/images/softmax/def_01_eq.png)


Буцах чиглэл

![Alt Text](https://e2eml.school/images/softmax/d_softmax_03.png)

## Cell 15

```python
class softmax:
    def __init__(self):
        pass
    def expansion(self, t):
        (a,) = t.shape
        Y = np.zeros((a,10))
        for i in range(0,a):
            Y[i,t[i]] = 1
        return Y
    def forward_pass(self, z):
        self.z =  z
        (p,t) = self.z.shape
        self.a = np.zeros((p,t))
        for i in range(0,p):
            z_shift = self.z[i] - np.max(self.z[i])
            exp_sum = np.exp(z_shift).sum()
            for ii in range(0,t):
                self.a[i,ii] = np.exp(z_shift[ii]) / exp_sum
        return self.a
    def backprop(self, Y):
        y = self.expansion(Y)
        self.grad = (self.a - y)
        return self.grad
    def applying_sgd(self):
        pass

```

## Cell 16

```python
class relu:
    def __init__(self):
        pass

    def forward_pass(self, z):
        self.mask = (z > 0).astype(np.float32)
        return np.maximum(0, z)

    def backprop(self, grad_previous):
        return grad_previous * self.mask

    def applying_sgd(self):
        pass


class padding:
    def __init__(self, pad=1):
        self.pad = pad

    def forward_pass(self, data):
        return np.pad(data, ((0, 0), (0, 0), (self.pad, self.pad), (self.pad, self.pad)), mode='constant', constant_values=0)

    def backprop(self, y):
        return y[:, :, self.pad:y.shape[2] - self.pad, self.pad:y.shape[3] - self.pad]

    def applying_sgd(self):
        pass


class reshaping:
    def __init__(self):
        pass

    def forward_pass(self, a):
        self.shape_a = a.shape
        return a.reshape(a.shape[0], -1)

    def backprop(self, q):
        return q.reshape(self.shape_a)

    def applying_sgd(self):
        pass


class cross_entropy:
    def __init__(self):
        self.epsilon = 1e-10

    def expansion(self, t):
        (a,) = t.shape
        Y = np.zeros((a, 10))
        for i in range(0, a):
            Y[i, t[i]] = 1
        return Y

    def loss(self, A, Y):
        exp_Y = self.expansion(Y)
        (u, i) = A.shape
        loss_matrix = np.zeros((u, i))
        for j in range(u):
            for jj in range(i):
                if exp_Y[j, jj] == 0:
                    loss_matrix[j, jj] = np.log(1 - A[j, jj] + self.epsilon)
                else:
                    loss_matrix[j, jj] = np.log(A[j, jj] + self.epsilon)
        return ((-(loss_matrix.sum())) / u)


class accuracy:
    def __init__(self):
        pass

    def value(self, out, Y):
        self.out = np.argmax(out, axis=1)
        p = self.out.shape[0]
        total = 0
        for i in range(p):
            if Y[i] == self.out[i]:
                total += 1
        return total / p

class ConvNet:
    def __init__(self, Network):
        self.Network = Network

    def forward_pass(self, X):
        n = X
        for i in self.Network:
            n = i.forward_pass(n)
        return n

    def backprop(self, Y):
        m = Y
        for i in reversed(self.Network):
            m = i.backprop(m)

    def applying_sgd(self):
        for i in self.Network:
            i.applying_sgd()
```

## Cell 17

```python
# Бүх MNIST сургалтын өгөгдлийг ашиглах
(Xtr, Ytr), (Xte, Yte) = Mnist.load_data()
X_training = Xtr / 255.0
Y_training = Ytr
X_test = Xte / 255.0

X_training = X_training[:, np.newaxis, :, :]
X_test = X_test[:, np.newaxis, :, :]
al = 0.01

complete_NN = ConvNet([
    padding(1),
    ConvLayer(filter_dim=3, num_kern=16, stride=1, pad=0, alpha=al),
    Pooling(pool_dim=2, stride=2),
    relu(),
    padding(1),
    ConvLayer(filter_dim=3, num_kern=32, stride=1, pad=0, alpha=al),
    Pooling(pool_dim=2, stride=2),
    relu(),
    ConvLayer(filter_dim=3, num_kern=64, stride=1, pad=0, alpha=al),
    reshaping(),
    Linear_Layer(64 * 5 * 5, 64, alpha=al),
    relu(),
    Linear_Layer(64, 10, alpha=al),
    softmax()
])

CE = cross_entropy()
acc = accuracy()
epochs = 1
batches = 64
total_samples = X_training.shape[0]
print(f"Нийт сургалтын өгөгдөл: {total_samples}")
print(f"Batch size: {batches}")
print(f"Batch тоо нэг epoch-т: {total_samples // batches}")
print(f"Epochs: {epochs}\\n")
for epoch in range(epochs):
    print(f"\\n{'=' * 60}")
    print(f"EPOCH {epoch + 1}/{epochs}")
    print(f"{'=' * 60}")
    k = 0
    batch_num = 0
    for j in range(batches, total_samples + 1, batches):
        batch_num += 1
        out = complete_NN.forward_pass(X_training[k:j])
        loss = CE.loss(out, Y_training[k:j])
        accur = acc.value(out, Y_training[k:j]) * 100
        if batch_num % 10 == 0 or batch_num == 1:
            print(f"Batch {batch_num:3d}/{total_samples // batches} \t Loss: {loss:.4f} \t Accuracy: {accur:.2f}%")
        complete_NN.backprop(Y_training[k:j])
        complete_NN.applying_sgd()
        k = j
    out_epoch = complete_NN.forward_pass(X_training)
    epoch_loss = CE.loss(out_epoch, Y_training)
    epoch_acc = acc.value(out_epoch, Y_training) * 100
    print(f"\\nEpoch {epoch + 1} дууслаа - Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.2f}%")
print(f"\\n{'=' * 60}")
print("ЭЦСИЙН ҮР ДҮН")
print(f"{'=' * 60}")
out = complete_NN.forward_pass(X_training)
final_train_loss = CE.loss(out, Y_training)
final_train_acc = acc.value(out, Y_training) * 100
print(f"Сургалтын багц: Loss = {final_train_loss:.4f}, Accuracy = {final_train_acc:.2f}%")
out_test = complete_NN.forward_pass(X_test)
test_acc = acc.value(out_test, Yte) * 100
print(f"Тестийн багц:   Accuracy = {test_acc:.2f}%")
print(f"{'=' * 60}")
```

# Даалгавар

3. Загварын суралцаж буй параметрүүдийн тоог гаргах
4. Сургалтын өгөгдлийг бүгдийг ашиглан сургалт хийх
5. Илүү гүн загварт сургалт хийх
6. Үр дүнг илүү сайн гаргах талаарх дүгнэлт хийх

## Cell 19

```python
def count_trainable_parameters(network):
    """
    Сүлжээний суралцаж буй параметрүүдийн тоог тооцоолно
    """
    total_params = 0

    for layer in network.Network:
        layer_params = 0
        layer_name = layer.__class__.__name__

        if isinstance(layer, ConvLayer):
            # Convolutional давхарга: filter + bias
            in_channels = layer.W.shape[1] if layer.W is not None else 1
            filter_params = layer.num_kernels * in_channels * layer.filter_dim * layer.filter_dim
            bias_params = layer.num_kernels
            layer_params = filter_params + bias_params
            print(f"{layer_name}: filters ({layer.num_kernels}x{in_channels}x{layer.filter_dim}x{layer.filter_dim}) + bias ({layer.num_kernels}) = {filter_params} + {bias_params} = {layer_params}")

        elif isinstance(layer, Linear_Layer):
            # Шугаман давхарга: Theta matrix + bias vector
            theta_params = layer.Theta.shape[0] * layer.Theta.shape[1]
            bias_params = layer.bias.shape[0]
            layer_params = theta_params + bias_params
            print(f"{layer_name}: Theta ({layer.Theta.shape[0]}x{layer.Theta.shape[1]}) + bias ({layer.bias.shape[0]}) = {theta_params} + {bias_params} = {layer_params}")

        else:
            # Бусад давхаргууд (relu, pooling, padding, reshaping, softmax) параметргүй
            continue

        total_params += layer_params

    print(f"\n{'='*60}")
    print(f"Нийт суралцаж буй параметрүүд: {total_params:,}")
    print(f"{'='*60}")

    return total_params

# Загварын параметрүүдийг тооцоолох
total = count_trainable_parameters(complete_NN)
```

## Cell 20

```python
X_training = Xtr  # Бүх 60,000 зураг
Y_training = Ytr
print(X_training.shape)
print(Y_training.shape)
```

## Cell 21

```python


# Бүх MNIST сургалтын өгөгдлийг ашиглах
(Xtr, Ytr), (Xte, Yte) = Mnist.load_data()
X_training = Xtr  # Бүх 60,000 зураг
Y_training = Ytr
X_training = X_training/255

# Тест өгөгдлийг бэлдэх
X_test = Xte/255

al = 0.3
stopper = 85.0

complete_NN = ConvNet([
                        padding(),
                        ConvLayer(),
                        Pooling(),
                        relu(),
                        padding(),
                        ConvLayer(),
                        Pooling(),
                        relu(),
                        ConvLayer(),
                        relu(),
                        reshaping(),
                        Linear_Layer(5*5, 24, alpha = al),
                        relu(),
                        Linear_Layer(24, 10, alpha = al),
                        softmax()])
CE = cross_entropy()
acc = accuracy()
epochs = 3
broke = 0
batches = 100  # Batch size
total_samples = X_training.shape[0]  # 60000

print(f"Нийт сургалтын өгөгдөл: {total_samples}")
print(f"Batch size: {batches}")
print(f"Batch тоо нэг epoch-т: {total_samples // batches}")
print(f"Epochs: {epochs}\n")

for epoch in range(epochs):
    print(f"\n{'='*60}")
    print(f"EPOCH {epoch+1}/{epochs}")
    print(f"{'='*60}")

    k = 0
    batch_num = 0

    # Бүх өгөгдлөөр гүйх
    for j in range(batches, total_samples + 1, batches):
        batch_num += 1

        # Forward pass
        out = complete_NN.forward_pass(X_training[k:j])

        # Loss болон accuracy тооцоолох
        loss = CE.loss(out, Y_training[k:j])
        accur = acc.value(out, Y_training[k:j]) * 100

        # 10 batch тутамд хэвлэх
        if batch_num % 10 == 0 or batch_num == 1:
            print(f"Batch {batch_num:3d}/{total_samples//batches} \t Loss: {loss:.4f} \t Accuracy: {accur:.2f}%")

        # Зорилтот accuracy-д хүрсэн эсэхийг шалгах
        if accur >= stopper:
            broke = 1
            print(f"\n✓ Зорилтот accuracy {stopper}%-д хүрсэн!")
            break

        # Backward pass болон weight update
        complete_NN.backprop(Y_training[k:j])
        complete_NN.applying_sgd()

        k = j

    if broke == 1:
        break

    # Epoch дууссаны дараа нийт үр дүн
    out_epoch = complete_NN.forward_pass(X_training)
    epoch_loss = CE.loss(out_epoch, Y_training)
    epoch_acc = acc.value(out_epoch, Y_training) * 100
    print(f"\nEpoch {epoch+1} дууслаа - Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.2f}%")

# Эцсийн үр дүн сургалтын багц дээр
print(f"\n{'='*60}")
print("ЭЦСИЙН ҮР ДҮН")
print(f"{'='*60}")

out = complete_NN.forward_pass(X_training)
final_train_loss = CE.loss(out, Y_training)
final_train_acc = acc.value(out, Y_training) * 100
print(f"Сургалтын багц: Loss = {final_train_loss:.4f}, Accuracy = {final_train_acc:.2f}%")

# Тест багц дээр үр дүн гаргах
out_test = complete_NN.forward_pass(X_test)
test_acc = acc.value(out_test, Yte) * 100
print(f"Тестийн багц:   Accuracy = {test_acc:.2f}%")
print(f"{'='*60}")
```

