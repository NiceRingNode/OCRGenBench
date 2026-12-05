from transformers import AutoModel, AutoProcessor
from PIL import Image
import torch
from diffusers.utils import load_image

model = AutoModel.from_pretrained(
    "your/path/to/illume-plus-qwen2-5-7b-hf",
    torch_dtype=torch.bfloat16,
    attn_implementation='flash_attention_2',  # OR 'sdpa' for Ascend NPUs
    low_cpu_mem_usage=True,
    trust_remote_code=True
).eval().cuda()
processor = AutoProcessor.from_pretrained("your/path/to/illume-plus-qwen2-5-7b-hf", trust_remote_code=True)

# set the vision tokenizer for decoding image. 
dualvitok = AutoModel.from_pretrained('your/path/to/dualvitok', trust_remote_code=True, torch_dtype=torch.bfloat16)
processor.set_vision_tokenizer(dualvitok)

# (Optional): set the sdxl diffusion decoder. It will enable upsample 2x image resolution.
processor.load_diffusion_vision_detokenizer("your/path/to/dualvitok-sdxl-decoder")

def illumeplus_generate_func(input_prompt):
    target_image_resolution = (512, 512)
    resolution_tag = processor.get_resolution_tag_from_resolution(target_image_resolution)
    prompt = processor.default_generation_template.format(resolution_tag=resolution_tag, content=input_prompt)

    # "Generate a random image of {resolution_tag}\n"
    uncond_prompt = processor.default_generation_unconditional_template.format(resolution_tag=resolution_tag)

    inputs = dict(
        text=[
            {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
            {"role": "user", "content": [{"type": "text", "text": prompt}]}
        ]
    )

    # If using the classifier-free guidance please set the unconditional prompt 
    # It's only needed with guidance_scale > 1.0
    uncond_inputs = dict(
        text=[
            {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
            {"role": "user", "content": [{"type": "text", "text": uncond_prompt}]}
        ]
    )
    ### End of processing the prompt for image generation 

    # run processors
    inputs = processor(**inputs, return_tensors="pt")
    inputs = inputs.to(model.device)

    uncond_inputs = processor(**uncond_inputs, return_tensors="pt")
    uncond_inputs = uncond_inputs.to(model.device)

    # prepare generation arguments
    gen_kwargs = dict(
        max_new_tokens=2048, do_sample=True,
    )

    image_gen_kwargs = dict(
        negative_image_prompt_ids=uncond_inputs.input_ids,
        negative_image_prompt_attention_mask=uncond_inputs.attention_mask,
        target_image_resolution=target_image_resolution,
        guidance_scale=2.0,
        image_semantic_temperature=1.0,
        image_semantic_top_k=2048,
        image_semantic_top_p=1.0,
        image_pixel_temperature=1.0,
        image_pixel_top_k=2048 * 3,
        image_pixel_top_p=1.0,
    )

    # run generation
    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs, **image_gen_kwargs)
        outputs = outputs[:, inputs['input_ids'].shape[1]:]
        outputs_text = processor.batch_decode(outputs, skip_special_tokens=True)

    # It extract the image tokens of each image and replace the image tokens with the `image_placeholder` in order.
    generated_text, image_embed_inds_list, list_image_token_parts = processor.parse_text_image(
        outputs_text[0],
        image_placeholder='<image_out>'
    )

    # batch decoding the image by using the DualViTok.
    vq_decoded_images = processor.decode_images(image_embed_inds_list, target_resolution=target_image_resolution)

    # batch decoding the image by using the sdxl diffusion decoder.
    # The output image resolution would be [target_image_resolution[0] * 2, target_image_resolution[1] * 2]
    # diffusion_decoded_images = processor.decode_images(image_embed_inds_list, target_resolution=target_image_resolution, use_diffusion=True, diffusion_cfg_scale=2.0. diffusion_num_inference_steps=20)

    # vq_decoded_images[0].save('vq_decoded_cat.png')
    return vq_decoded_images[0]

def transform_image_nearest_resolution_ratio(image,target_resolutions=None):
    if target_resolutions is None:
        target_resolutions = [
            (256, 256), (512, 512), (384, 640), (640, 384),
            (512, 384), (384, 512), (256, 384), (384, 256),
            (256, 512), (512, 256)
        ]
    
    orig_width, orig_height = image.size
    orig_ratio = orig_width / orig_height
    min_diff = float('inf')
    best_resolution = target_resolutions[0]
    
    for width, height in target_resolutions:
        target_ratio = width / height
        ratio_diff = abs(orig_ratio - target_ratio)
        
        if ratio_diff < min_diff:
            min_diff = ratio_diff
            best_resolution = (width, height)
    
    resized_image = image.resize(best_resolution, Image.Resampling.LANCZOS)
    return resized_image

def load_and_concat_images(input_image_path1, input_image_path2):
    input_image1 = load_image(input_image_path1)
    input_image2 = load_image(input_image_path2)
    
    width1, height1 = input_image1.size
    width2, height2 = input_image2.size
    
    concat_width = width1 + width2
    concat_height = max(height1, height2)
    
    concat_image = Image.new('RGB', (concat_width, concat_height), (255, 255, 255))
    concat_image.paste(input_image1, (0, 0))
    concat_image.paste(input_image2, (width1, 0))

    resized_width = concat_width
    resized_height = concat_height
    
    return concat_image, resized_width, resized_height

def edit_impl(input_prompt,image):
    original_size = image.size

    image = transform_image_nearest_resolution_ratio(image)
    target_resolution = image.size[::-1]
    print(target_resolution,original_size)
    resolution_tag = processor.get_resolution_tag_from_resolution(target_resolution)

    editing_prompt = processor.default_editing_template.format(resolution_tag=resolution_tag, content=input_prompt)

    inputs = dict(
        text=[
            {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
            {"role": "user", "content": [{"type", "image"}, {"type": "text", "text": editing_prompt},]}
        ],
        images=[image]
    )

    uncond_prompt = processor.default_editing_unconditional_template.format(resolution_tag=resolution_tag)
    uncond_inputs = dict(
        text=[
            {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
            {"role": "user", "content": [{"type", "image"}, {"type": "text", "text": uncond_prompt}]}
        ],
        images=[image]
    )
    inputs = processor(**inputs, return_tensors="pt")
    inputs = inputs.to(model.device)
    uncond_inputs = processor(**uncond_inputs, return_tensors="pt")
    uncond_inputs = uncond_inputs.to(model.device)

    image_gen_kwargs = dict(
        negative_image_prompt_ids=uncond_inputs.input_ids,
        negative_image_prompt_attention_mask=uncond_inputs.attention_mask,
        target_image_resolution=target_resolution,
        guidance_scale=1.5,
        image_semantic_temperature=0.8,
        image_semantic_top_k=512,
        image_semantic_top_p=0.8,
        image_pixel_temperature=0.8,
        image_pixel_top_k=512 * 3,
        image_pixel_top_p=0.8,
    )

    gen_kwargs = dict(
        max_new_tokens=2048, do_sample=True
    )

    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs, **image_gen_kwargs)
        outputs = outputs[:, inputs['input_ids'].shape[1]:]
        outputs_text = processor.batch_decode(outputs, skip_special_tokens=True)

    # It extract the image tokens of each image and replace the image tokens with the `image_placeholder` in order.
    generated_text, image_embed_inds_list, list_image_token_parts = processor.parse_text_image(outputs_text[0],
                                                                                            image_placeholder='<image_out>')

    # batch decoding the image by using the DualViTok.
    vq_decoded_images = processor.decode_images(image_embed_inds_list, target_resolution=target_resolution)

    # batch decoding the image by using the sdxl diffusion decoder.
    # The output image resolution would be [target_image_resolution[0] * 2, target_image_resolution[1] * 2]
    diffusion_decoded_images = processor.decode_images(image_embed_inds_list, target_resolution=target_resolution,
                                                    use_diffusion=True, diffusion_cfg_scale=2.0,
                                                    diffusion_num_inference_steps=20)

    vq_decoded_images_unpadded = processor.unpad_and_resize_back(vq_decoded_images[0], *original_size)
    diffusion_decoded_images_unpadded = processor.unpad_and_resize_back(diffusion_decoded_images[0], *original_size)
    return vq_decoded_images_unpadded

def illumeplus_edit_func(input_prompt=None, input_image_path1=None, input_image_path2=None):
    torch.cuda.empty_cache()
    if input_image_path1 is not None and input_image_path2 is None:
        input_image = load_image(input_image_path1)
        image = edit_impl(input_prompt=input_prompt,image=input_image)
        return image
    elif input_image_path1 is not None and input_image_path2 is not None:
        concat_image, resized_width, resized_height = load_and_concat_images(input_image_path1, input_image_path2)
        image = edit_impl(input_prompt=input_prompt,image=concat_image)
        return image

    