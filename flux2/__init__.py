import torch
from diffusers import Flux2Pipeline
from diffusers.utils import load_image
from accelerate import infer_auto_device_map, dispatch_model
from PIL import Image
import math

def load_flux2(path="your/path/to/FLUX.2-dev"):
    torch.cuda.empty_cache()
    torch_dtype = torch.bfloat16

    pipe = Flux2Pipeline.from_pretrained(
        path,
        torch_dtype=torch_dtype,
        device_map=None,
        low_cpu_mem_usage=True
    )
    text_encoder_max_memory = {
        0: "26GB",
        1: "12GB",
        2: "0GB",
        3: "0GB",
        "cpu": "100GB"
    }
    text_encoder_device_map = infer_auto_device_map(
        pipe.text_encoder,
        max_memory=text_encoder_max_memory,
        no_split_module_classes=[
            "PixtralAttentionLayer",
            "MistralDecoderLayer",
            "Mistral3MultiModalProjector",
        ],
        dtype=torch_dtype
    )
    pipe.text_encoder = dispatch_model(pipe.text_encoder,device_map=text_encoder_device_map)

    transformer_max_memory = {
        0: "0GB",
        1: "16GB",
        2: "28GB", # Less memory allocated to GPU 2
        3: "34GB", # More memeory allocated to GPU 3
        "cpu": "100GB"
    }
    transformer_device_map = infer_auto_device_map(
        pipe.transformer,
        max_memory=transformer_max_memory,
        no_split_module_classes=["Flux2TransformerBlock", "Flux2SingleTransformerBlock"],
        dtype=torch_dtype
    )
    pipe.transformer = dispatch_model(
        pipe.transformer,
        device_map=transformer_device_map
    )
    pipe.vae = pipe.vae.to("cuda:0")

    return pipe

model = load_flux2("/media/l/disk4/zpr/EvalBench/flux2/FLUX.2-dev")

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

def flux2_edit_func(input_prompt=None, input_image_path1=None, input_image_path2=None):
    torch.cuda.empty_cache()
    if input_image_path1 is not None and input_image_path2 is None:
        input_image = load_image(input_image_path1)
        input_image = resize_if_aspect_ratio_exceed(input_image)
        input_image = resize_min_edge_to_64(input_image)
        width,height = input_image.size
        # if width * height > 802816:
        #     ratio = (802816 / (width * height)) ** 0.5
        #     resized_width = int(width * ratio)
        #     resized_height = int(height * ratio)
        #     input_image = input_image.resize((resized_width,resized_height))
        # else:
        #     resized_width = int(width)
        #     resized_height = int(height)
        image = model(prompt=input_prompt,image=[input_image],generator=torch.Generator().manual_seed(42),num_inference_steps=50,guidance_scale=4).images[0]
        return image
    elif input_image_path1 is not None and input_image_path2 is not None:
        image1 = load_image(input_image_path1)
        image2 = load_image(input_image_path2)
        image1 = resize_if_aspect_ratio_exceed(image1)
        image2 = resize_if_aspect_ratio_exceed(image2)
        image1 = resize_min_edge_to_64(image1)
        image2 = resize_min_edge_to_64(image2)
        image = model(prompt=input_prompt,image=[image1,image2],generator=torch.Generator().manual_seed(42),num_inference_steps=50,guidance_scale=4,
        ).images[0]
        return image

def flux2_generate_func(input_prompt=None):
    torch.cuda.empty_cache()
    image = model(prompt=input_prompt,generator=torch.Generator().manual_seed(42),num_inference_steps=50,guidance_scale=4).images[0]
    return image