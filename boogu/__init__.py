import torch
import math
from PIL import Image
import diffusers.utils.dynamic_modules_utils as _dmu
from boogu.pipelines.boogu.pipeline_boogu import BooguImagePipeline

MODEL_PATH = "your/path/to/Boogu-Image-0.1-Edit"

def load_boogu(path=MODEL_PATH):
    dtype = torch.bfloat16
    pipe = BooguImagePipeline.from_pretrained(path, torch_dtype=dtype)
    pipe = pipe.to("cuda")
    return pipe

pipe = load_boogu()

def rounded_int(num, base=32):
    return base * round(num / base)

def resize_if_aspect_ratio_exceed(image, max_ratio=4):
    w, h = image.size
    ratio = max(w / h, h / w)
    if ratio <= max_ratio:
        return image
    if w > h:
        new_h = int(math.ceil(w / max_ratio))
        image = image.resize((w, new_h), Image.BICUBIC)
    else:
        new_w = int(math.ceil(h / max_ratio))
        image = image.resize((new_w, h), Image.BICUBIC)
    return image


def boogu_edit_func(input_prompt=None, input_image_path1=None, input_image_path2=None):
    torch.cuda.empty_cache()
    images = []
    if input_image_path1 is not None:
        img1 = Image.open(input_image_path1).convert("RGB")
        img1 = resize_if_aspect_ratio_exceed(img1)

        width, height = img1.size
        if width * height >= 1536 * 1536:
            ratio = (1536 * 1536 / (width * height)) ** 0.5
            width = rounded_int(int(width * ratio))
            height = rounded_int(int(height * ratio))
        else:
            width = rounded_int(width)
            height = rounded_int(height)
        img1 = img1.resize((width, height),Image.LANCZOS)
        images.append(img1)
    if input_image_path2 is not None:
        img2 = Image.open(input_image_path2).convert("RGB")
        img2 = resize_if_aspect_ratio_exceed(img2)

        width, height = img2.size
        if width * height >= 1536 * 1536:
            ratio = (1536 * 1536 / (width * height)) ** 0.5
            width = rounded_int(int(width * ratio))
            height = rounded_int(int(height * ratio))
        else:
            width = rounded_int(width)
            height = rounded_int(height)
        img2 = img2.resize((width, height),Image.LANCZOS)
        images.append(img2)

    result = pipe(
        instruction=input_prompt,
        input_images=[images],
        height=height,
        width=width,
        num_inference_steps=50,
        text_guidance_scale=5.0,
        image_guidance_scale=1.0,
        generator=torch.Generator(device="cuda").manual_seed(42),
        output_type="pil",
        device="cuda",
    )
    return result.images[0]

def boogu_generate_func(input_prompt=None):
    torch.cuda.empty_cache()
    result = pipe(
        instruction=input_prompt,
        height=1024,
        width=1024,
        num_inference_steps=50,
        text_guidance_scale=5.0,
        image_guidance_scale=1.0,
        generator=torch.Generator(device="cuda").manual_seed(42),
        output_type="pil",
        device="cuda",
    )
    return result.images[0]
    