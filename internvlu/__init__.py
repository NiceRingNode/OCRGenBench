import torch
from PIL import Image
from .internvlu_model import InternVLUPipeline

pipeline = InternVLUPipeline.from_pretrained("your/path/to/InternVL-U", torch_dtype=torch.bfloat16)
pipeline = pipeline.to('cuda')

def resize(input_images):
    if not isinstance(input_images,list):
        input_images = [input_images]
    resize_images = []
    for img in input_images:
        width, height = img.size
        max_ = 0
        print('original',width, height)
        if height > width:
            calculated_width = int(width / height * 1024) 
            calculated_height = 1024
        else:
            calculated_height = int(height / width * 1024)
            calculated_width = 1024
        width = calculated_width // 32 * 32
        height = calculated_height // 32 * 32
        print(width, height)
        print(calculated_width, calculated_height)
        img = img.resize((width, height), resample=Image.BICUBIC)
        resize_images.append(img)

    real_width, real_height = resize_images[0].size
    if len(resize_images) == 1:
        return resize_images[0], real_width, real_height
    else:
        return resize_images, real_width, real_height

def clamp_size(input_images, max_size=1440, min_short=96):
    if not isinstance(input_images, list):
        input_images = [input_images]
    resized_images = []
    for img in input_images:
        w, h = img.size
        if max(w, h) > max_size:
            scale = max_size / max(w, h)
            img = img.resize((int(w * scale), int(h * scale)), resample=Image.BICUBIC)
        if min(w, h) < min_short:
            scale = min_short / min(w, h)
            img = img.resize((int(w * scale), int(h * scale)), resample=Image.BICUBIC)
        resized_images.append(img)
    w, h = resized_images[0].size
    if len(resized_images) == 1:
        return resized_images[0], w, h
    else:
        return resized_images, w, h

def load_and_concat_images(input_image_path1, input_image_path2, max_pixels=802816):
    """
    加载两张图片，水平拼接，然后按比例缩放到不超过max_pixels
    """
    # 加载两张图片
    input_image1 = Image.open(input_image_path1).convert("RGB")
    input_image2 = Image.open(input_image_path2).convert("RGB")
    
    # 水平拼接（假设是左右拼接，也可以改成上下拼接）
    width1, height1 = input_image1.size
    width2, height2 = input_image2.size
    
    # 拼接方式1：水平拼接（左右）
    concat_width = width1 + width2
    concat_height = max(height1, height2)
    
    # 创建拼接画布
    concat_image = Image.new('RGB', (concat_width, concat_height), (255, 255, 255))
    concat_image.paste(input_image1, (0, 0))
    concat_image.paste(input_image2, (width1, 0))
    
    # # 计算拼接后的总像素
    # total_pixels = concat_width * concat_height
    
    # # 如果超过最大像素，按比例缩放
    # if total_pixels > max_pixels:
    #     ratio = (max_pixels / total_pixels) ** 0.5
    #     resized_width = int(concat_width * ratio)
    #     resized_height = int(concat_height * ratio)
    #     concat_image = concat_image.resize((resized_width, resized_height), Image.LANCZOS)
    # else:
    #     resized_width = concat_width
    #     resized_height = concat_height
    
    return concat_image #resized_width, resized_height

def internvlu_edit_func(input_prompt=None, input_image_path1=None, input_image_path2=None):
    # torch.cuda.empty_cache()
    if input_image_path1 is not None and input_image_path2 is None:
        input_image1 = Image.open(input_image_path1).convert("RGB")
        input_image1, width, height = clamp_size(input_image1)
        output = pipeline(
            prompt=input_prompt,
            image=input_image1,
            num_beams=5,
            height=height,
            width=width,
            generation_mode="text_image",
            generator=torch.Generator(device="cuda").manual_seed(42),
        )
        image = output.images[0]
        return image
    elif input_image_path1 is not None and input_image_path2 is not None:
        input_image = load_and_concat_images(input_image_path1,input_image_path2)
        input_image, width, height = clamp_size(input_image)
        output = pipeline(
            prompt=input_prompt,
            image=input_image,
            num_beams=5,
            height=height,
            width=width,
            generation_mode="text_image",
            generator=torch.Generator(device="cuda").manual_seed(42),
        )
        image = output.images[0]
        return image
    
def internvlu_generate_func(input_prompt=None):
    # torch.cuda.empty_cache()
    with torch.no_grad():
        image = pipeline(
            prompt=input_prompt,
            generation_mode="text_image",
            generator=torch.Generator(device="cuda").manual_seed(42)
        ).images[0]
    return image