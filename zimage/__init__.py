import torch
from diffusers import ZImagePipeline

# 1. Load the pipeline
# Use bfloat16 for optimal performance on supported GPUs
pipe = ZImagePipeline.from_pretrained(
    "your/path/to/Z-Image-Turbo",
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=False,
)
pipe.to("cuda")

def zimage_generate_func(input_prompt):
    image = pipe(
        prompt=input_prompt,
        height=1024,
        width=1024,
        # num_inference_steps=9,  # This actually results in 8 DiT forwards
        # guidance_scale=0.0,     # Guidance should be 0 for the Turbo models
        num_inference_steps=50,
        guidance_scale=4.0,     # Guidance should be 4.0 for the Base models
        generator=torch.Generator("cuda").manual_seed(42),
    ).images[0]
    return image

zimage_edit_func = None