# 2026_computer_vision/Lab_11,12.ipynb

Source notebook: [`2026_computer_vision/Lab_11,12.ipynb`](../2026_computer_vision/Lab_11,12.ipynb)

## Сэдэв: Diffusion finetune skycrapers 6. Алхам 1: base model болон шаардлагатай зургуудыг татаж авах

Huggingface python пакетуудыг суулгах

## Cell 3

```python
%%capture
!pip install git+https://github.com/huggingface/diffusers.git
!pip install accelerate
!pip install datasets
!pip install bitsandbytes
```

Fine-tuning хийх суурь (base) загварт зориулж орчны хувьсагч (environment variable) тохируулах.

## Cell 5

```python
%env MODEL_NAME=stable-diffusion-v1-5/stable-diffusion-v1-5
```

Үүсгэх (generation) үед загвараас буцаан гаргасан зургуудын жагсаалтыг дүрслэн харуулах энгийн функц тодорхойлох

## Cell 7

```python
def plot_images(images):
    from matplotlib import pyplot as plt
    plt.figure()
    f, axarr = plt.subplots(1, len(images), figsize=(20,10))
    for ax, img in zip(axarr.flatten(), images):
        ax.imshow(img)
        ax.axis('off')
    plt.show()
```

Stable Diffusion загварыг ачаалж, түүнээс дээж (sample) авахад шаардлагатай Python сангуудыг импортлох.

## Cell 9

```python
from huggingface_hub import login

login(token="<HF_TOKEN>") #read
```

## Cell 10

```python
import huggingface_hub
huggingface_hub.login(token="<HF_TOKEN>")
```

## Cell 11

```python
import os
import torch

from diffusers import StableDiffusionPipeline
from diffusers import DiffusionPipeline
```

Энэ алхамд бид загварыг эхлүүлж (initialize), GPU руу шилжүүлнэ. Энэ командыг ажиллуулахын тулд Google Colab дээр зөв runtime-ийг сонгох шаардлагатай. Мөн энэ алхам нь загварыг татаж авах процессыг эхлүүлнэ. Загварын хэмжээ хэдэн GB байдаг тул бага зэрэг хугацаа шаардагдаж магадгүй.

## Cell 13

```python
import torch
from diffusers import StableDiffusionPipeline

MODEL_NAME = "stable-diffusion-v1-5/stable-diffusion-v1-5"

pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    use_safetensors=True,
)
pipe = pipe.to("cuda")
```

Бид зураг үүсгэхэд ашиглах текстэн prompt-ийг тохируулж, дараа нь бодит зураг үүсгэх процессыг ажиллуулна.

## Cell 15

```python
prompt = "isometric view of a skyscraper in the style of a city building game"
images = pipe(prompt, num_images_per_prompt=6).images
```

Өмнө тодорхойлсон функцээр суурь загвараас гарсан зургуудыг графикаар харуулъя

## Cell 17

```python
plot_images(images)
```

**Анхаарах зүйл:** Бодит сургалтыг эхлүүлэхийн тулд GPU-ийн санах ойг чөлөөлөх шаардлагатай. Иймээс Python-ийн хувьсагчдыг устгаж, garbage collector ашиглан шаардлагагүй санах ойг цэвэрлэнэ. Эцэст нь torch ашиглан GPU-ийн санах ойг бүрэн чөлөөлнө.

## Cell 19

```python
# Flush the GPU memory to be able to run the training
del pipe
del images
```

## Cell 20

```python
import gc
gc.collect()
torch.cuda.empty_cache()
```

## Алхам 2: Fine-tune the model

Датасет болон fine-tuning скрипт агуулсан Hugging Face-ийн кодыг clone хийж татаж авъя.

## Cell 23

```python
!git clone https://huggingface.co/datasets/Loulblemo/diffusion_skyscrapers_city_building
!git clone https://github.com/huggingface/diffusers.git
```

Fine-tuning скриптэд ашиглах зарим тохиргооны параметрүүд (flags), хэрэглэгдэх датасет болон давталтын тоог тохируулна. Бидний сонгосон датасет жижиг бөгөөд Google Colab-ийн үнэгүй хувилбарыг ашиглан хурдтай fine-tuning хийхийг зорьж байгаа тул сургалтыг зөвхөн 50 epoch-оор явуулна.

## Cell 25

```python
%%capture
%env dataset_name=diffusion_skyscrapers_city_building
# No need to train the model for long to see meaningful results.
%env max_training_epochs = 50
```

Одоо бодит fine-tuning скриптийг ажиллуулъя.
**Анхаарах зүйл**: Хэрвээ Google Colab-ийн үнэгүй T4 GPU дээр сургахыг хүсэж байвал, дараах flag-ийг заавал нэмэх ёстой:

## Cell 27

```python
# The --use_8bit_adam flag is crucial to be able to train on the T4 GPU which has only 15GB of memory
!accelerate launch diffusers/examples/text_to_image/train_text_to_image.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --dataset_name=$dataset_name \
  --use_ema \
  --use_8bit_adam \
  --resolution=512 --center_crop --random_flip \
  --train_batch_size=1 \
  --gradient_accumulation_steps=4 \
  --gradient_checkpointing \
  --mixed_precision="fp16" \
  --max_train_steps=$max_training_epochs \
  --learning_rate=1e-05 \
  --max_grad_norm=1 \
  --lr_scheduler="constant" --lr_warmup_steps=0 \
  --output_dir="city-building-model"
```

## Алхам 3: Fine-tuning хийсэн загвараас дээж (sample) авах.

Шинэ (fine-tuned) загварыг GPU дээр ачаалж байна (энэ удаа ямар ч файлыг татах шаардлагагүй, учир нь загварыг локал фолдерт хадгалсан). Дараа нь хэд хэдэн зургийн дээж үүсгэнэ

Шинэ зургууд үүслээ! Fine-tuning процессын үр дүнд зургийн чанар сайжирах бөгөөд эцсийн үр дүнд fine-tuning хэрхэн нөлөөлж байгааг харж болно.

## Cell 31

```python
plot_images(images)
```

# Даалгавар

1. өөрийн 100 хүртэлх зураг болон тайлбартай санг форматын дагуу үүсгэн stablediffision2,3 загваруудын аль нэгийг сонгон сургана. https://huggingface.co/datasets/Loulblemo/diffusion_skyscrapers_city_building

2. man on the moon with space suit. текстийг ашиглан өөрийгөө саран дээр байгаагаар зуруулна.

## Cell 33

```python
from google.colab import files
import zipfile
import os

# 1. Zip файл upload хийх
uploaded = files.upload()

# 2. Upload хийсэн zip файлын нэр авах
zip_name = list(uploaded.keys())[0]
print("Uploaded:", zip_name)

# 3. Задлах folder
extract_dir = "/content/my_dataset"
os.makedirs(extract_dir, exist_ok=True)

# 4. Zip задлах
with zipfile.ZipFile(zip_name, 'r') as zip_ref:
    zip_ref.extractall(extract_dir)

print("Dataset extracted to:", extract_dir)
```

## Cell 34

```python
!ls -R /content/my_dataset | head -100
```

## Cell 35

```python
import json
from pathlib import Path

DATASET_DIR = Path("/content/my_dataset")
TRIGGER = "Asian woman"   # өөрийгөө дуудах trigger word

image_exts = [".jpg", ".jpeg", ".png", ".webp"]

items = []

for img_path in sorted(DATASET_DIR.iterdir()):
    if img_path.suffix.lower() not in image_exts:
        continue

    txt_path = img_path.with_suffix(".txt")

    if not txt_path.exists():
        print("Caption байхгүй:", img_path.name)
        continue

    caption = txt_path.read_text(encoding="utf-8").strip()

    # Caption дотор trigger word байхгүй бол автоматаар нэмнэ
    if TRIGGER not in caption:
        caption = f"a photo of {TRIGGER}, {caption}"

    items.append({
        "file_name": img_path.name,
        "text": caption
    })

metadata_path = DATASET_DIR / "metadata.jsonl"

with open(metadata_path, "w", encoding="utf-8") as f:
    for item in items:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print("Created:", metadata_path)
print("Total images:", len(items))
```

## Cell 36

```python
!head -5 /content/my_dataset/metadata.jsonl
```

## Cell 37

```python
!git clone https://github.com/huggingface/diffusers
%cd diffusers
!pip install .
%cd examples/text_to_image
!pip install -r requirements.txt
!pip install bitsandbytes xformers
!accelerate config default
```

## Cell 38

```python


import huggingface_hub
huggingface_hub.login(token="<HF_TOKEN>")
```

## Cell 39

```python
MODEL_NAME = "sd2-community/stable-diffusion-2-1-base"
TRAIN_DIR = "/content/my_dataset"
OUTPUT_DIR = "/content/sd2-self-model"

!accelerate launch train_text_to_image.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --train_data_dir=$TRAIN_DIR \
  --resolution=512 \
  --center_crop \
  --random_flip \
  --train_batch_size=1 \
  --gradient_accumulation_steps=4 \
  --gradient_checkpointing \
  --mixed_precision="fp16" \
  --use_8bit_adam \
  --enable_xformers_memory_efficient_attention \
  --max_train_steps=800 \
  --learning_rate=1e-6 \
  --lr_scheduler="constant" \
  --lr_warmup_steps=0 \
  --output_dir=$OUTPUT_DIR
```

## Cell 40

```python
import torch
from diffusers import StableDiffusionPipeline
from IPython.display import display

MODEL_DIR = "/content/sd2-self-model"  # training output folder

pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_DIR,
    torch_dtype=torch.float16
).to("cuda")

pipe.enable_attention_slicing()

prompt = """
a realistic photo of asian femalev, Asian woman on the moon wearing a white astronaut space suit,
transparent helmet visor, face clearly visible inside helmet,
standing on the lunar surface, planet earth in the background,
stars in space, cinematic lighting, realistic photo, highly detailed
"""

negative_prompt = """
helmet covering face, black visor, hidden face, mask, blurry, low quality,
distorted face, bad anatomy, extra fingers, deformed body,
text, watermark, logo, signature
"""

image = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    num_inference_steps=35,
    guidance_scale=7.5
).images[0]

image.save("/content/sks_person_moon.png")
display(image)
display(image)

image.save("/content/man_on_the_moon.png")
display(image)
```

## Cell 41

```python
from transformers import Qwen2VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info
import os
import json
from tqdm import tqdm
from pathlib import Path
import torch

class ImageCaptioner:
    def __init__(self, model_path="/workspace/Qwen2-VL-7B"):
        # Initialize model
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype="auto",
            device_map="auto"
        )

        # Initialize processor with custom settings
        min_pixels = 256*28*28
        max_pixels = 1280*28*28
        self.processor = AutoProcessor.from_pretrained(
            model_path,
            min_pixels=min_pixels,
            max_pixels=max_pixels
        )

    def generate_caption(self, image_path):
        """Generate caption for a single image"""
        try:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "image": image_path,
                        },
                        {
                            "type": "text",
                            "text": """Please provide a detailed description of this image, including:
                            1. Main subjects and their appearance if in image female or individual or adult person or woman please tell as ***asian woman***
                            2. Pose, expression, and actions
                            3. Clothing and accessories
                            4. Background and setting
                            5. Lighting and atmosphere
                            6. Camera angle and composition
                            Create a natural, comprehensive description."""
                        },
                    ],
                }
            ]

            # Prepare for inference
            text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to("cuda")

            # Generate caption
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=200,
                do_sample=True,
                temperature=0.7,
                top_p=0.9
            )

            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]

            caption = self.processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            )[0]

            return caption.strip()

        except Exception as e:
            print(f"Error processing {image_path}: {str(e)}")
            return None

    def process_dataset(self, image_dir, output_file):
        """Process all images in a directory and save captions"""
        image_dir = Path(image_dir)
        captions = {}

        # Get all image files
        image_files = []
        for ext in ['.jpg', '.jpeg', '.png']:
            image_files.extend(list(image_dir.glob(f'*{ext}')))

        print(f"Found {len(image_files)} images to process")

        # Process each image
        for img_path in tqdm(image_files, desc="Generating captions"):
            caption = self.generate_caption(str(img_path))
            if caption:
                captions[img_path.name] = caption

        # Save captions
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(captions, f, indent=2, ensure_ascii=False)

        print(f"Saved {len(captions)} captions to {output_file}")
        return captions

def prepare_training_data(image_dir, output_dir):
    """Prepare complete dataset for SD3 training"""
    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    # Initialize captioner
    captioner = ImageCaptioner()

    # Generate and save captions
    captions_file = output_dir / "captions.json"
    captions = captioner.process_dataset(image_dir, captions_file)

    # Create metadata file
    metadata = {
        "dataset_info": {
            "total_images": len(captions),
            "caption_file": str(captions_file),
            "image_dir": str(image_dir)
        }
    }

    with open(output_dir / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)

    print("\nDataset preparation complete!")
    print(f"Total images processed: {len(captions)}")
    print(f"Captions saved to: {captions_file}")
    print(f"Metadata saved to: {output_dir / 'metadata.json'}")

if __name__ == "__main__":
    # Set your directories
    IMAGE_DIR = "/workspace/zurag"  # Your image directory
    OUTPUT_DIR = "/workspace/captions"  # Where to save captions

    # Process dataset
    prepare_training_data(IMAGE_DIR, OUTPUT_DIR)
```

