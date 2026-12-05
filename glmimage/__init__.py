import torch, os
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
from diffusers.pipelines.glm_image import GlmImagePipeline
from PIL import Image
import math

pipe = GlmImagePipeline.from_pretrained("your/path/to/GLM-Image", torch_dtype=torch.bfloat16, device_map="cuda")

def glmimage_generate_func(input_prompt):
    torch.cuda.empty_cache()
    for h, w in [(32*32, 36*32), (36*32, 36*32), (32*32, 32*32)]:
        try:
            image = pipe(
                prompt=input_prompt,
                height=h,
                width=w,
                num_inference_steps=50,
                guidance_scale=1.5,
                generator=torch.Generator(device="cuda").manual_seed(42),
            ).images[0]
            return image
        except RuntimeError as e:
            if 'invalid for input of size' in str(e) or '_upsample_token_ids' in str(e):
                print(f'  T2I token mismatch at {h}x{w}, retrying next size')
                torch.cuda.empty_cache()
                continue
            raise

def rounded_int(num, base=32):
    scale = int(round(num / base, 0))
    return base * scale

def resize_if_aspect_ratio_exceed(image, max_ratio=3.9):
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

def compute_aligned_size(pipe, image):
    """Compute height/width that aligns processor grid with diffusion hidden_states."""
    import warnings
    w, h = image.size
    messages = [{'role': 'user', 'content': [{'type': 'image', 'image': image}, {'type': 'text', 'text': 'x'}]}]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        inputs = pipe.processor.apply_chat_template(messages, tokenize=True, return_dict=True, return_tensors='pt', target_h=h, target_w=w)
    grid = inputs.get('image_grid_thw')
    _, gh, gw = grid[0].tolist()
    aligned_h = int(gh) * 32
    aligned_w = int(gw) * 32
    return aligned_w, aligned_h

def glmimage_edit_func(input_prompt=None, input_image_path1=None, input_image_path2=None):
    torch.cuda.empty_cache()
    if input_image_path1 is not None and input_image_path2 is None:
        input_image = Image.open(input_image_path1).convert("RGB")
        input_image = resize_if_aspect_ratio_exceed(input_image)
        width, height = input_image.size
        if width * height >= 1920 * 1440:
            ratio = (1920 * 1440 / (width * height)) ** 0.5 * 0.7
            width = rounded_int(int(width * ratio))
            height = rounded_int(int(height * ratio))
            input_image = input_image.resize((width,height), Image.LANCZOS)
        for _scale in [1.0, 1.5, 2.0]:
            if _scale > 1.0:
                input_image = Image.open(input_image_path1).convert("RGB")
                input_image = resize_if_aspect_ratio_exceed(input_image)
                w0, h0 = input_image.size
                input_image = input_image.resize((int(w0*_scale)//32*32, int(h0*_scale)//32*32), Image.LANCZOS)
            width, height = compute_aligned_size(pipe, input_image)
            input_image = input_image.resize((width, height), Image.LANCZOS)
            try:
                image = pipe(
                    prompt=input_prompt,
                    image=[input_image],
                    height=height,
                    width=width,
                    num_inference_steps=50,
                    guidance_scale=1.5,
                    generator=torch.Generator(device="cuda").manual_seed(42),
                ).images[0]
                return image
            except RuntimeError as e:
                if 'invalid for input of size' in str(e) and _scale < 2.0:
                    print(f'  Prior token mismatch at scale={_scale}, retrying with {_scale+0.5}x')
                    torch.cuda.empty_cache()
                    continue
                raise
    elif input_image_path1 is not None and input_image_path2 is not None:
        input_image1 = Image.open(input_image_path1).convert("RGB")
        input_image2 = Image.open(input_image_path2).convert("RGB")
        input_image1 = resize_if_aspect_ratio_exceed(input_image1)
        input_image2 = resize_if_aspect_ratio_exceed(input_image2)
        width, height = input_image1.size
        print(width,height)
        if width * height >= 1920 * 1440:
            ratio = (1920 * 1440 / (width * height)) ** 0.5 * 0.8
            width = rounded_int(int(width * ratio))
            height = rounded_int(int(height * ratio))
            input_image1 = input_image1.resize((width,height), Image.LANCZOS)
        else:
            ratio = (1920 * 1440 / (width * height)) ** 0.5 * 0.8
            width = rounded_int(int(width * ratio))
            height = rounded_int(int(height * ratio))
            input_image1 = input_image1.resize((width,height), Image.LANCZOS)
        width, height = compute_aligned_size(pipe, input_image1)
        print(width,height)
        input_image1 = input_image1.resize((width, height), Image.LANCZOS)
        input_image2 = input_image2.resize((width, height), Image.LANCZOS)
        # import pdb;pdb.set_trace()
        image = pipe(
            prompt=input_prompt,
            image=[input_image1,input_image2],
            height=height, # Must set height even it is same as input image
            width=width, # Must set width even it is same as input image
            num_inference_steps=50,
            guidance_scale=1.5,
            generator=torch.Generator(device="cuda").manual_seed(42),
        ).images[0]
        return image