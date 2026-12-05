# -*- coding: utf-8 -*-

import torch,os
from .generate import BagelImageGeneratorAccelerate
from .edit import BagelImageEditorAccelerate
from PIL import Image
from accelerate import init_empty_weights, load_checkpoint_and_dispatch, infer_auto_device_map
from safetensors.torch import load_file
from .data.data_utils import add_special_tokens
from .modeling.bagel import BagelConfig, Bagel, Qwen2Config, Qwen2ForCausalLM, SiglipVisionConfig, SiglipVisionModel
from .modeling.qwen2 import Qwen2Tokenizer
from .modeling.autoencoder import load_ae

def pil_img2rgb(image):
    if image.mode == "RGBA" or image.info.get("transparency", None) is not None:
        image = image.convert("RGBA")
        white = Image.new(mode="RGB", size=image.size, color=(255, 255, 255))
        white.paste(image, mask=image.split()[3])
        image = white
    else:
        image = image.convert("RGB")
    return image

class BagelModelLoader:    
    def __init__(self, model_path, max_latent_size=64, max_memory_per_gpu="20GB", 
                 vae_device="cuda:1", use_accelerate=True, custom_device_map=None):
        self.model_path = model_path
        self.max_latent_size = max_latent_size
        self.max_memory_per_gpu = max_memory_per_gpu
        self.vae_device = vae_device
        self.use_accelerate = use_accelerate
        self.custom_device_map = custom_device_map
        print(f"Available GPUs: {torch.cuda.device_count()}")
        
    def load_configs(self):
        llm_config = Qwen2Config.from_json_file(os.path.join(self.model_path, "llm_config.json"))
        llm_config.qk_norm = True
        llm_config.tie_word_embeddings = False
        llm_config.layer_module = "Qwen2MoTDecoderLayer"
        vit_config = SiglipVisionConfig.from_json_file(os.path.join(self.model_path, "vit_config.json"))
        vit_config.rope = False
        vit_config.num_hidden_layers = vit_config.num_hidden_layers - 1
        vae_model, vae_config = load_ae(local_path=os.path.join(self.model_path, "ae.safetensors"))
        return llm_config, vit_config, vae_model, vae_config
    
    def load_tokenizer(self):
        tokenizer = Qwen2Tokenizer.from_pretrained(self.model_path)
        tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)
        return tokenizer, new_token_ids
    
    def create_model_config(self, llm_config, vit_config, vae_config):
        return BagelConfig(
            visual_gen=True,
            visual_und=True,
            llm_config=llm_config, 
            vit_config=vit_config,
            vae_config=vae_config,
            vit_max_num_patch_per_side=70,
            connector_act='gelu_pytorch_tanh',
            latent_patch_size=2,
            max_latent_size=self.max_latent_size,
        )
    
    def create_device_map(self, model):
        if self.custom_device_map:
            return self.custom_device_map
        
        num_gpus = torch.cuda.device_count()
        if num_gpus == 0:
            raise RuntimeError("No GPUs available")
        
        max_memory = {}
        for i in range(num_gpus):
            max_memory[i] = self.max_memory_per_gpu
        
        print(f"Memory allocation: {max_memory}")
        
        device_map = infer_auto_device_map(
            model,
            max_memory=max_memory,
            no_split_module_classes=["Qwen2MoTDecoderLayer", "SiglipEncoderLayer"],
            dtype=torch.float16
        )
        
        print("Device map:", device_map)
        return device_map
    
    def load_model_with_accelerate(self, model, device_map):
        model_state_dict_path = os.path.join(self.model_path, "ema.safetensors")
        model = load_checkpoint_and_dispatch(
            model,
            checkpoint=model_state_dict_path,
            device_map=device_map,
            dtype=torch.float16,
            force_hooks=True,
            strict=False,
            offload_folder=None,
            offload_state_dict=False,
        )
        return model
    
    def load_model_single_gpu(self, model, device="cuda:0"):
        model_state_dict_path = os.path.join(self.model_path, "ema.safetensors")
        model_state_dict = load_file(model_state_dict_path, device="cpu")
        msg = model.load_state_dict(model_state_dict, strict=False)
        print("Model loading message:", msg)
        del model_state_dict
        
        model = model.to(device).eval()
        return model
    
    def initialize_empty_model(self, config, llm_config, vit_config):
        if self.use_accelerate:
            with init_empty_weights():
                language_model = Qwen2ForCausalLM(llm_config)
                vit_model = SiglipVisionModel(vit_config)
                model = Bagel(language_model, vit_model, config)
                model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config)
        else:
            language_model = Qwen2ForCausalLM(llm_config)
            vit_model = SiglipVisionModel(vit_config)
            model = Bagel(language_model, vit_model, config)
            model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config)
        
        return model
    
    def load_complete_model(self):
        print(f"Loading model from {self.model_path}")
        print(f"Using Accelerate: {self.use_accelerate}")
        
        llm_config, vit_config, vae_model, vae_config = self.load_configs()
        tokenizer, new_token_ids = self.load_tokenizer()
        config = self.create_model_config(llm_config, vit_config, vae_config)
        model = self.initialize_empty_model(config, llm_config, vit_config)
        
        if self.use_accelerate:
            device_map = self.create_device_map(model)
            model = self.load_model_with_accelerate(model, device_map)
        else:
            device_map = None
            model = self.load_model_single_gpu(model)
        
        # 6. 处理VAE模型
        vae_model = vae_model.to(self.vae_device).eval()
        
        model.eval()
        print("Model loaded successfully")
        return {
            'model': model,
            'vae_model': vae_model,
            'tokenizer': tokenizer,
            'new_token_ids': new_token_ids,
            'device_map': device_map,
            'configs': {
                'llm_config': llm_config,
                'vit_config': vit_config,
                'vae_config': vae_config,
                'bagel_config': config
            }
        }

model_path = 'your/path/to/BAGEL-7B-MoT'
loader = BagelModelLoader(model_path,max_memory_per_gpu='24GB',vae_device='cuda:1')
model = loader.load_complete_model()
generator = BagelImageGeneratorAccelerate(model=model, resolution=896)
editor = BagelImageEditorAccelerate(model=model)

def bagel_generate_func(input_prompt=None):
    torch.cuda.empty_cache()
    cfg_scale = 4.0
    num_timesteps = 50
    image, thinking = generator.generate_with_thinking(input_prompt, cfg_scale=cfg_scale, num_timesteps=num_timesteps)
    return image

def bagel_edit_func(input_prompt=None, input_image_path1=None, input_image_path2=None):
    torch.cuda.empty_cache()
    images = []
    if input_image_path1 is not None:
        input_image = pil_img2rgb(Image.open(input_image_path1))
        images.append(input_image)
    if input_image_path2 is not None:
        input_image = pil_img2rgb(Image.open(input_image_path2))
        images.append(input_image)

    cfg_text_scale = 4.0
    cfg_img_scale = 2.0
    num_timesteps = 50
    image, thinking = editor.edit_image_with_thinking(images=images, prompt=input_prompt, cfg_text_scale=cfg_text_scale,
        cfg_img_scale=cfg_img_scale, num_timesteps=num_timesteps)
    return image