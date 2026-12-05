import torch
from diffusers import OvisImagePipeline

pipe = OvisImagePipeline.from_pretrained('your/path/to/Ovis-Image-7B', torch_dtype=torch.bfloat16)
pipe.to("cuda")

def ovis_generate_func(input_prompt):
    torch.cuda.empty_cache()
    image = pipe(input_prompt, negative_prompt="", num_inference_steps=50, guidance_scale=5.0).images[0]
    return image

ovis_edit_func = None