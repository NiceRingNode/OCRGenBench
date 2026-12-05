import torch
from diffusers import FluxKontextPipeline
from diffusers.utils import load_image
from PIL import Image

pipe = FluxKontextPipeline.from_pretrained("your/path/to/Flux1-Kontext-Dev", torch_dtype=torch.bfloat16)
pipe.to("cuda")

def load_and_concat_images(input_image_path1, input_image_path2, max_pixels=802816):
    input_image1 = load_image(input_image_path1)
    input_image2 = load_image(input_image_path2)
    
    width1, height1 = input_image1.size
    width2, height2 = input_image2.size
    
    concat_width = width1 + width2
    concat_height = max(height1, height2)
    concat_image = Image.new('RGB', (concat_width, concat_height), (255, 255, 255))
    concat_image.paste(input_image1, (0, 0))
    concat_image.paste(input_image2, (width1, 0))
    total_pixels = concat_width * concat_height
    
    # 如果超过最大像素，按比例缩放
    if total_pixels > max_pixels:
        ratio = (max_pixels / total_pixels) ** 0.5
        resized_width = int(concat_width * ratio)
        resized_height = int(concat_height * ratio)
        concat_image = concat_image.resize((resized_width, resized_height), Image.LANCZOS)
    else:
        resized_width = concat_width
        resized_height = concat_height
    
    return concat_image, resized_width, resized_height

def fluxkontext_edit_func(input_prompt=None, input_image_path1=None, input_image_path2=None):
    torch.cuda.empty_cache()
    if input_image_path1 is not None and input_image_path2 is None:
        input_image = load_image(input_image_path1)
        width,height = input_image.size
        if width * height > 802816:
            ratio = (802816 / (width * height)) ** 0.5
            resized_width = int(width * ratio)
            resized_height = int(height * ratio)
            input_image = input_image.resize((resized_width,resized_height))
        else:
            resized_width = int(width)
            resized_height = int(height)
        image = pipe(image=input_image,prompt=input_prompt,guidance_scale=2.5,height=resized_height,width=resized_width,max_area=896 * 896).images[0]
        return image
    elif input_image_path1 is not None and input_image_path2 is not None:
        concat_image, resized_width, resized_height = load_and_concat_images(input_image_path1, input_image_path2)
        image = pipe(image=concat_image,prompt=input_prompt,guidance_scale=2.5,height=resized_height,width=resized_width,max_area=896 * 896).images[0]
        return image

def fluxkontext_generate_func(input_prompt=None):
    torch.cuda.empty_cache()
    image = pipe(prompt=input_prompt,guidance_scale=2.5).images[0]
    return image