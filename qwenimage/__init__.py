# -*- coding: utf-8 -*-

import torch
from .model import QwenImageGenerateEditPipeliine
from PIL import Image

model_name = "your/path/to/Qwen-Image-Edit-2511"
model = QwenImageGenerateEditPipeliine.from_pretrained(model_name,torch_dtype=torch.bfloat16,device_map='balanced')

def qwenimage_generate_func(input_prompt=None):
    # torch.cuda.empty_cache()
    with torch.inference_mode():
        image = model(
            image=None,
            prompt=input_prompt,
            negative_prompt=" ",
            width=None,
            height=None,
            num_images_per_prompt=1,
            # guidance_scale=1.0,
            num_inference_steps=50,
            true_cfg_scale=4.0,
            generator=torch.manual_seed(42),
        ).images[0]
    return image

def qwenimage_edit_func(input_prompt=None, input_image_path1=None, input_image_path2=None):
    # torch.cuda.empty_cache()
    input_images = []
    if input_image_path1 is not None:
        init_image1 = Image.open(input_image_path1).convert('RGB')
        if init_image1.size[1] >= 1500:
            ratio = 1500 / init_image1.size[1]
            init_image1 = init_image1.resize((int(init_image1.size[0] * ratio),int(init_image1.size[1] * ratio)))
        if init_image1.size[0] >= 1500 and init_image1.size[0] > init_image1.size[1]:
            ratio = 1500 / init_image1.size[0]
            init_image1 = init_image1.resize((int(init_image1.size[0] * ratio),int(init_image1.size[1] * ratio)))
        input_images.append(init_image1)
    if input_image_path2 is not None: 
        init_image2 = Image.open(input_image_path2).convert('RGB')
        init_image2 = init_image2.resize((init_image1.size[0],init_image1.size[1]))
        input_images.append(init_image2)

    with torch.inference_mode():
        image = model(
            prompt=input_prompt,
            image=input_images,
            height=input_images[0].height,
            width=input_images[0].width,
            num_images_per_prompt=1,
            num_inference_steps=50,
            true_cfg_scale=4.0,
            negative_prompt=' ',
            generator=torch.manual_seed(42),
        ).images[0]
    return image