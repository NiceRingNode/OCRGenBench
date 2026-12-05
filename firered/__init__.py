import argparse
from pathlib import Path
import torch
from PIL import Image
from diffusers import QwenImageEditPlusPipeline

def load_pipeline(model_path: str) -> QwenImageEditPlusPipeline:
    """Load FireRed image edit pipeline."""
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map='balanced'
    )
    pipe.set_progress_bar_config(disable=None)
    return pipe

pipeline = load_pipeline('your/path/to/FireRed-Image-Edit-1.1')

firered_generate_func = None

def firered_edit_func(input_prompt=None, input_image_path1=None, input_image_path2=None):
    # torch.cuda.empty_cache()
    input_images = []
    if input_image_path1 is not None:
        init_image1 = Image.open(input_image_path1).convert('RGB')
        # if init_image1.size[1] >= 1500:
        #     ratio = 1500 / init_image1.size[1]
        #     init_image1 = init_image1.resize((int(init_image1.size[0] * ratio),int(init_image1.size[1] * ratio)))
        # if init_image1.size[0] >= 1500 and init_image1.size[0] > init_image1.size[1]:
        #     ratio = 1500 / init_image1.size[0]
        #     init_image1 = init_image1.resize((int(init_image1.size[0] * ratio),int(init_image1.size[1] * ratio)))
        input_images.append(init_image1)
    if input_image_path2 is not None: 
        init_image2 = Image.open(input_image_path2).convert('RGB')
        init_image2 = init_image2.resize((init_image1.size[0],init_image1.size[1]))
        input_images.append(init_image2)

    inputs = {
        "image": input_images,
        "prompt": input_prompt,
        "generator": torch.Generator(device="cuda").manual_seed(42),
        "true_cfg_scale": 4.0,
        "negative_prompt": " ",
        "num_inference_steps": 40,
        "num_images_per_prompt": 1,
    }

    with torch.inference_mode():
        result = pipeline(**inputs)
        image = result.images[0]
    return image