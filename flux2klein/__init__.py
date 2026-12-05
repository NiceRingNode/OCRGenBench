# -*- coding: utf-8 -*-

import torch, math
from diffusers import Flux2KleinPipeline
from diffusers.utils import load_image
from PIL import Image

dtype = torch.bfloat16
device = 'cuda'
pipe = Flux2KleinPipeline.from_pretrained("your/path/to/FLUX.2-klein-9B", torch_dtype=dtype).to(device)
pipe.enable_model_cpu_offload()

def resize_if_aspect_ratio_exceed(image, max_ratio=8.0):
    w, h = image.size
    ratio = max(w / h, h / w)
    if ratio <= max_ratio:
        return image
    if w > h:
        new_w = w
        new_h = int(math.ceil(w / max_ratio))
    else:
        new_h = h
        new_w = int(math.ceil(h / max_ratio))
    image = image.resize((new_w, new_h), Image.BICUBIC)
    return image

def resize_min_edge_to_64(image):
    w, h = image.size
    min_edge = min(w, h)
    if min_edge >= 64:
        return image
    scale = 64 / min_edge
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    return image.resize((new_w, new_h), Image.BICUBIC)

def flux2klein_edit_func(input_prompt=None, input_image_path1=None, input_image_path2=None):
    # torch.cuda.empty_cache()
    if input_image_path1 is not None and input_image_path2 is None:
        input_image = load_image(input_image_path1)
        input_image = resize_if_aspect_ratio_exceed(input_image)
        input_image = resize_min_edge_to_64(input_image)
        width,height = input_image.size
        if width * height >= 2880 * 2160:
            ratio = (2880 * 2160 / (width * height)) ** 0.5
            width = int(width * ratio)
            height = int(height * ratio)
            input_image = input_image.resize((width,height), Image.LANCZOS)
        image = pipe(image=[input_image],prompt=input_prompt,guidance_scale=1.0,height=height,width=width).images[0]
        return image
    elif input_image_path1 is not None and input_image_path2 is not None:
        input_image1 = load_image(input_image_path1)
        input_image2 = load_image(input_image_path2)
        input_image1 = resize_if_aspect_ratio_exceed(input_image1)
        input_image2 = resize_if_aspect_ratio_exceed(input_image2)
        width,height = input_image1.size
        if width * height >= 2880 * 2160:
            ratio = (2880 * 2160 / (width * height)) ** 0.5 * 0.8
            width = int(width * ratio)
            height = int(height * ratio)
            input_image1 = input_image1.resize((width,height), Image.LANCZOS)
        width2, height2 = input_image2.size
        if width2 * height2 >= 2880 * 2160:
            ratio = (2880 * 2160 / (width * height)) ** 0.5 * 0.8
            width2 = int(width2 * ratio)
            height2 = int(height2 * ratio)
            input_image2 = input_image2.resize((width2,height2), Image.LANCZOS)
        image = pipe(image=[input_image1,input_image2],prompt=input_prompt,guidance_scale=1.0,height=height,width=width).images[0]
        return image

def flux2klein_generate_func(input_prompt=None):
    # torch.cuda.empty_cache()
    image = pipe(prompt=input_prompt,height=1024,width=1024,guidance_scale=1.0,num_inference_steps=20).images[0]
    return image