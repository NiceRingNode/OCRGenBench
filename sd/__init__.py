import torch, math
from PIL import Image
from diffusers import StableDiffusion3Pipeline, StableDiffusion3Img2ImgPipeline, SD3Transformer2DModel, AutoencoderKL, FlowMatchEulerDiscreteScheduler
from transformers import CLIPTextModelWithProjection, CLIPTokenizer, T5EncoderModel, T5TokenizerFast
from diffusers.utils import load_image

class StabelDiffusionUnifiedPipeline:
    def __init__(self, model_id):        
        self.transformer = SD3Transformer2DModel.from_pretrained(model_id, subfolder="transformer", torch_dtype=torch.bfloat16)
        self.vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.bfloat16)
 
        self.text_encoder = CLIPTextModelWithProjection.from_pretrained(model_id, subfolder="text_encoder", torch_dtype=torch.bfloat16)
        self.text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(model_id, subfolder="text_encoder_2", torch_dtype=torch.bfloat16)
        self.text_encoder_3 = T5EncoderModel.from_pretrained(model_id, subfolder="text_encoder_3", torch_dtype=torch.bfloat16)
        
        self.tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
        self.tokenizer_2 = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer_2")
        self.tokenizer_3 = T5TokenizerFast.from_pretrained(model_id, subfolder="tokenizer_3")            
        self.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(model_id, subfolder="scheduler")

        self.t2i_pipeline = self.create_t2i_pipeline()
        self.edit_pipeline = self.create_edit_pipeline()
            
    def create_t2i_pipeline(self):
        pipe = StableDiffusion3Pipeline(
            transformer=self.transformer,
            vae=self.vae,
            text_encoder=self.text_encoder,
            text_encoder_2=self.text_encoder_2,
            text_encoder_3=self.text_encoder_3,
            tokenizer=self.tokenizer,
            tokenizer_2=self.tokenizer_2,
            tokenizer_3=self.tokenizer_3,
            scheduler=self.scheduler,
        )
        pipe = pipe.to("cuda")
        return pipe
    
    def create_edit_pipeline(self):
        pipe = StableDiffusion3Img2ImgPipeline(
            transformer=self.transformer,
            vae=self.vae,
            text_encoder=self.text_encoder,
            text_encoder_2=self.text_encoder_2,
            text_encoder_3=self.text_encoder_3,
            tokenizer=self.tokenizer,
            tokenizer_2=self.tokenizer_2,
            tokenizer_3=self.tokenizer_3,
            scheduler=self.scheduler,
        )
        return pipe
    
    @torch.inference_mode()
    def generate(self, prompt, negative_prompt="", height=None, width=None, num_inference_steps=50, guidance_scale=4.5, **kwargs):
        image = self.t2i_pipeline(
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            **kwargs
        ).images[0]        
        return image
    
    @torch.inference_mode()
    def edit(self, prompt, image, height, width, negative_prompt="", strength=0.75, num_inference_steps=50, guidance_scale=4.5, **kwargs):
        if isinstance(image, str):
            image = load_image(image)
        result = self.edit_pipeline(
            prompt=prompt,
            image=image,
            height=height,
            width=width,
            negative_prompt=negative_prompt,
            strength=strength,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            **kwargs
        ).images[0]
        
        return result

def load_and_concat_images(input_image_path1, input_image_path2):
    # 加载两张图片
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

def rounded_int(num):
    scale = int(round(num / 16,0))
    return 16 * scale

def resize_if_exceed(image, max_blocks=160):
    w, h = image.size
    max_size = 16 * max_blocks  # 3072

    scale = 1.0
    if w / 16 > max_blocks or h / 16 > max_blocks:
        scale_w = max_size / w if w / 16 > max_blocks else 1.0
        scale_h = max_size / h if h / 16 > max_blocks else 1.0
        scale = min(scale_w, scale_h)

        new_w = int(math.floor(w * scale / 16) * 16)
        new_h = int(math.floor(h * scale / 16) * 16)
        image = image.resize((new_w, new_h), Image.BICUBIC)

    return image

model = StabelDiffusionUnifiedPipeline(model_id="your/path/to/stable-diffusion-3.5-large")

def sd_edit_func(input_prompt=None, input_image_path1=None, input_image_path2=None):
    torch.cuda.empty_cache()
    if input_image_path1 is not None and input_image_path2 is None:
        input_image = load_image(input_image_path1)
        input_image = resize_if_exceed(input_image)
        width,height = input_image.size
        width = rounded_int(width)
        height = rounded_int(height)
        image = model.edit(image=input_image,prompt=input_prompt,height=height,width=width)
        return image
    elif input_image_path1 is not None and input_image_path2 is not None:
        concat_image, resized_width, resized_height = load_and_concat_images(input_image_path1, input_image_path2)
        input_image = resize_if_exceed(concat_image)
        width,height = input_image.size
        width = rounded_int(width)
        height = rounded_int(height)
        image = model.edit(image=input_image,prompt=input_prompt,height=height,width=width)
        return image

def sd_generate_func(input_prompt=None):
    torch.cuda.empty_cache()
    image = model.generate(prompt=input_prompt)
    return image

if __name__ == "__main__":
    txt2img_result = model.generate(
        prompt="A serene Japanese garden with cherry blossoms, koi pond, stone lanterns, 4k, photorealistic",
        height=1024,
        width=1024,
        num_inference_steps=28,
        guidance_scale=4.5,
    )
    txt2img_result.save("output_txt2img.png")
    print("💾 txt2img saved to output_txt2img.png")
    
    img2img_result = model.edit(
        prompt="Process this document image to eliminate shadow artifacts and produce a clean, evenly lit version.",
        image="../OCRGenBench/modern/Deshadow/en_1.jpg",  # 或者从文件加载
        strength=0.7,  # 中等强度修改
        num_inference_steps=50,
        guidance_scale=4.5,
    )
    img2img_result.save("output_img2img.png")
    print("💾 img2img saved to output_img2img.png")