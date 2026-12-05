import os, torch
from PIL import Image, ImageOps
from accelerate import Accelerator
from diffusers.hooks import apply_group_offloading
from .omnigen2.pipelines.omnigen2.pipeline_omnigen2 import OmniGen2Pipeline
from .omnigen2.models.transformers.transformer_omnigen2 import OmniGen2Transformer2DModel

def load_pipeline(model_path, accelerator, weight_dtype=torch.bfloat16, transformer_path=None, transformer_lora_path=None, scheduler="euler", enable_model_cpu_offload=False, enable_sequential_cpu_offload=False, enable_group_offload=False, enable_teacache=False, rel_l1_thresh=0.05):
    pipeline = OmniGen2Pipeline.from_pretrained(model_path, torch_dtype=weight_dtype, trust_remote_code=True)

    if transformer_path:
        print(f"Transformer weights loaded from {transformer_path}")
        pipeline.transformer = OmniGen2Transformer2DModel.from_pretrained(transformer_path, torch_dtype=weight_dtype)
    else:
        pipeline.transformer = OmniGen2Transformer2DModel.from_pretrained(model_path, subfolder="transformer", torch_dtype=weight_dtype)

    if transformer_lora_path:
        print(f"LoRA weights loaded from {transformer_lora_path}")
        pipeline.load_lora_weights(transformer_lora_path)

    if enable_teacache:
        pipeline.transformer.enable_teacache = True
        pipeline.transformer.rel_l1_thresh = rel_l1_thresh

    if scheduler == "dpmsolver++":
        from omnigen2.schedulers.scheduling_dpmsolver_multistep import DPMSolverMultistepScheduler
        scheduler = DPMSolverMultistepScheduler(
            algorithm_type="dpmsolver++",
            solver_type="midpoint",
            solver_order=2,
            prediction_type="flow_prediction",
        )
        pipeline.scheduler = scheduler

    if enable_sequential_cpu_offload:
        pipeline.enable_sequential_cpu_offload()
    elif enable_model_cpu_offload:
        pipeline.enable_model_cpu_offload()
    elif enable_group_offload:
        apply_group_offloading(pipeline.transformer, onload_device=accelerator.device, offload_type="block_level", num_blocks_per_group=2, use_stream=True)
        apply_group_offloading(pipeline.mllm, onload_device=accelerator.device, offload_type="block_level", num_blocks_per_group=2, use_stream=True)
        apply_group_offloading(pipeline.vae, onload_device=accelerator.device, offload_type="block_level", num_blocks_per_group=2, use_stream=True)
    else:
        pipeline = pipeline.to(accelerator.device)
    return pipeline

model_path = 'your/path/to/OmniGen2'
accelerator = Accelerator(mixed_precision='bf16')
weight_dtype = torch.bfloat16
pipeline = load_pipeline(model_path, accelerator, weight_dtype)

def preprocess(input_image_path):
    input_images = None
    if input_image_path:
        input_images = []
        if isinstance(input_image_path, str):
            input_image_path = [input_image_path]
        if len(input_image_path) == 1 and os.path.isdir(input_image_path[0]):
            input_images = [Image.open(os.path.join(input_image_path[0], f)).convert("RGB") for f in os.listdir(input_image_path[0])]
        else:
            input_images = [Image.open(path).convert("RGB") for path in input_image_path]
        input_images = [ImageOps.exif_transpose(img) for img in input_images]
    return input_images

def generate(input_prompt, pipeline, accelerator, input_image_paths=None, width=1024, height=1024,
             negative_prompt="(((deformed))), blurry, over saturation, bad anatomy, disfigured, poorly drawn face, mutation, mutated, (extra_limb), (ugly), (poorly drawn hands), fused fingers, messy drawing, broken legs censor, censored, censor_bar",
             num_inference_steps=50, text_guidance_scale=5.0, image_guidance_scale=2.0, cfg_range_start=0.0, cfg_range_end=1.0, num_images_per_prompt=1, seed=0, max_sequence_length=1024):
    generator = torch.Generator(device=accelerator.device).manual_seed(seed)
    input_images = preprocess(input_image_paths)
    
    results = pipeline(
        prompt=input_prompt,
        input_images=input_images,
        width=width,
        height=height,
        num_inference_steps=num_inference_steps,
        max_sequence_length=max_sequence_length,
        text_guidance_scale=text_guidance_scale,
        image_guidance_scale=image_guidance_scale,
        cfg_range=(cfg_range_start, cfg_range_end),
        negative_prompt=negative_prompt,
        num_images_per_prompt=num_images_per_prompt,
        generator=generator,
        output_type="pil",
    ).images
    return results[0]

def omnigen2_generate_func(input_prompt=None):
    image = generate(input_prompt, pipeline, accelerator)
    return image

def omnigen2_edit_func(input_prompt=None, input_image_path1=None, input_image_path2=None):
    torch.cuda.empty_cache()
    image_paths = []
    if input_image_path1 is not None:
        image_paths.append(input_image_path1)
    if input_image_path2 is not None:
        image_paths.append(input_image_path2)
    image = generate(input_prompt, pipeline, accelerator, input_image_paths=image_paths)
    return image