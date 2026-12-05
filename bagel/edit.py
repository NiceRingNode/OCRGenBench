import os, argparse, torch, copy
from accelerate import init_empty_weights, load_checkpoint_and_dispatch, infer_auto_device_map
from safetensors.torch import load_file
from .data.data_utils import add_special_tokens, pil_img2rgb
from .data.transforms import ImageTransform
from .modeling.bagel import BagelConfig, Bagel, Qwen2Config, Qwen2ForCausalLM, SiglipVisionConfig, SiglipVisionModel
from .modeling.qwen2 import Qwen2Tokenizer
from .modeling.autoencoder import load_ae
from .modeling.bagel.qwen2_navit import NaiveCache
from PIL import Image

class BagelModelLoader:    
    def __init__(self, model_path, max_latent_size=64, max_memory_per_gpu="20GB", 
                 vae_device="cuda:2", use_accelerate=True, custom_device_map=None):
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
        
        # 1. 加载配置
        llm_config, vit_config, vae_model, vae_config = self.load_configs()
        
        # 2. 加载分词器
        tokenizer, new_token_ids = self.load_tokenizer()
        
        # 3. 创建模型配置
        config = self.create_model_config(llm_config, vit_config, vae_config)
        
        # 4. 初始化模型
        model = self.initialize_empty_model(config, llm_config, vit_config)
        
        # 5. 加载模型权重和设备映射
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

class BagelImageEditorAccelerate:
    def __init__(self, model):        
        seed = 42
        self._set_seed(seed)
        
        # Initialize transforms
        self.vae_transform = ImageTransform(1024, 512, 16)
        self.vit_transform = ImageTransform(980, 378, 14)
        
        self.model = model['model']
        self.vae_model = model['vae_model']
        self.tokenizer = model['tokenizer']
        self.new_token_ids = model['new_token_ids']
        self.device_map = model.get('device_map')
        self.configs = model['configs']

        self.SYSTEM_PROMPT = '''You should first think about the planning process in the mind and then generate the image. 
The planning process is enclosed within <think> </think> tags, i.e. <think> planning process here </think> image here'''
        
        print("Image editor initialized successfully")
        if hasattr(self, 'device_map') and self.device_map:
            self._print_device_map()
    
    def _set_seed(self, seed):
        if seed is not None:
            import random
            import numpy as np
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
    
    def _print_device_map(self):
        """Print device mapping information"""
        print("\n" + "="*50)
        print("IMAGE EDITOR DEVICE MAPPING")
        print("="*50)
        
        for name, device in self.device_map.items():
            print(f"{name}: {device}")
        
        print("="*50 + "\n")
    
    def _get_primary_device(self):
        """Get the primary device (where most parameters are located)"""
        devices = list(self.device_map.values())
        device_counts = {}
        for device in devices:
            if isinstance(device, int):
                device = f"cuda:{device}"
            device_counts[device] = device_counts.get(device, 0) + 1
        
        primary_device = max(device_counts, key=device_counts.get)
        return primary_device
    
    def _move_inputs_to_device(self, inputs, target_device):
        """Move input tensors to target device"""
        if isinstance(inputs, dict):
            return {k: self._move_inputs_to_device(v, target_device) for k, v in inputs.items()}
        elif isinstance(inputs, (list, tuple)):
            return type(inputs)(self._move_inputs_to_device(item, target_device) for item in inputs)
        elif isinstance(inputs, torch.Tensor):
            return inputs.to(target_device)
        else:
            return inputs
    
    def _apply_scale(self, width, height, scale):
        """Apply scale to width and height, ensuring divisibility by 16"""
        def _make_divisible(value, stride):
            return max(stride, int(round(value / stride) * stride))
        
        new_width = round(width * scale)
        new_height = round(height * scale)
        new_width = _make_divisible(new_width, 16)
        new_height = _make_divisible(new_height, 16)
        return new_width, new_height
    
    def _calculate_output_size(self, images, max_image_size=1024, min_image_size=512, img_size=None):
        """Calculate output image size"""
        if img_size is None:
            w, h = images[0].size
            scale = min(max_image_size / max(w, h), 1.0)
            scale = max(scale, min_image_size / min(w, h))
            w, h = self._apply_scale(w, h, scale)
        else:
            h, w = img_size
        
        if max(w, h) > max_image_size:
            scale = max_image_size / max(w, h)
            w, h = self._apply_scale(w, h, scale)
        
        print(f"Image size: H-{h} W-{w}")
        return h, w
    
    def to_module_device(self, tensor, module):
        if tensor is None:
            return None
        device = None
        
        try:
            device = next(module.parameters()).device
        except StopIteration:
            try:
                device = next(module.buffers()).device
            except StopIteration:
                for child in module.modules():
                    try:
                        device = next(child.parameters()).device
                        break
                    except StopIteration:
                        continue
        if device is not None:
            return tensor.to(device, non_blocking=True)
        return tensor
    
    def edit_image_with_thinking(self, images, prompt, num_timesteps=50, 
                                cfg_text_scale=4.0, cfg_img_scale=2.0,
                                cfg_interval=[0, 1.0], cfg_renorm_min=0., 
                                cfg_type="serial_text_img", cfg_renorm_type="text_channel", 
                                timestep_shift=3.0, max_image_size=1024, min_image_size=512, 
                                img_size=None, max_length=2048, simple_think=False):
        """
        Edit image with thinking process
        
        Args:
            images (list): List of PIL Images to edit
            prompt (str): Editing instruction prompt
            num_timesteps (int): Number of diffusion timesteps
            cfg_text_scale (float): CFG scale for text guidance
            cfg_img_scale (float): CFG scale for image guidance
            cfg_interval (list): CFG interval
            cfg_renorm_min (float): CFG renormalization minimum
            cfg_type (str): CFG type
            cfg_renorm_type (str): CFG renormalization type
            timestep_shift (float): Timestep shift parameter
            max_image_size (int): Maximum output image size
            min_image_size (int): Minimum output image size
            img_size (tuple): Fixed output size (H, W), if None auto-calculate
            max_length (int): Maximum length for text generation
            simple_think (bool): Whether to use simple thinking mode
            
        Returns:
            tuple: (PIL.Image, str) - Edited image and thinking process
        """
        primary_device = self._get_primary_device()
        
        # Calculate output size
        h, w = self._calculate_output_size(images, max_image_size, min_image_size, img_size)
        
        past_key_values = NaiveCache(self.model.config.llm_config.num_hidden_layers)
        newlens = [0]
        new_rope = [0]
        
        # System prompt
        generation_input, newlens, new_rope = self.model.prepare_prompts(
            curr_kvlens=newlens,
            curr_rope=new_rope, 
            prompts=[self.SYSTEM_PROMPT],
            tokenizer=self.tokenizer, 
            new_token_ids=self.new_token_ids,
        )
        generation_input = self._move_inputs_to_device(generation_input, primary_device)
        
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            past_key_values = self.model.forward_cache_update_text(past_key_values, **generation_input)
        
        # Process input images
        for image in images:
            # Add VAE
            generation_input, newlens, new_rope = self.model.prepare_vae_images(
                curr_kvlens=newlens,
                curr_rope=new_rope, 
                images=[image],
                transforms=self.vae_transform, 
                new_token_ids=self.new_token_ids,
            )
            generation_input = self._move_inputs_to_device(generation_input, primary_device)
            
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                past_key_values = self.model.forward_cache_update_vae(self.vae_model, past_key_values, **generation_input)

            # Add ViT
            generation_input, newlens, new_rope = self.model.prepare_vit_images(
                curr_kvlens=newlens,
                curr_rope=new_rope, 
                images=[image],
                transforms=self.vit_transform, 
                new_token_ids=self.new_token_ids,
            )
            generation_input = self._move_inputs_to_device(generation_input, primary_device)
            
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                past_key_values = self.model.forward_cache_update_vit(past_key_values, **generation_input)
        
        # Generate thinking process
        tmp_past_key_values = copy.deepcopy(past_key_values)
        tmp_newlens = copy.deepcopy(newlens)
        tmp_new_rope = copy.deepcopy(new_rope)
        
        tmp_generation_input, tmp_newlens, tmp_new_rope = self.model.prepare_prompts(
            curr_kvlens=tmp_newlens,
            curr_rope=tmp_new_rope, 
            prompts=[prompt],
            tokenizer=self.tokenizer, 
            new_token_ids=self.new_token_ids,
        )
        tmp_generation_input = self._move_inputs_to_device(tmp_generation_input, primary_device)
        
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            tmp_past_key_values = self.model.forward_cache_update_text(tmp_past_key_values, **tmp_generation_input)
        
        tmp_generation_input = self.model.prepare_start_tokens(tmp_newlens, tmp_new_rope, self.new_token_ids)
        tmp_generation_input = self._move_inputs_to_device(tmp_generation_input, primary_device)
        
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            unpacked_latent = self.model.generate_text(
                past_key_values=tmp_past_key_values,
                max_length=max_length,
                do_sample=True,
                temperature=0.3,
                end_token_id=self.new_token_ids['eos_token_id'],
                **tmp_generation_input,
            )
            output = self.tokenizer.decode(unpacked_latent[:,0])
            think_output = output.split('<|im_end|>')[0].split('<|im_start|>')[1]
        
        print("="*30, "original think", "="*30)
        print(think_output)
        
        if simple_think:
            think_output_list = think_output.split("</think>")
            if len(think_output_list) > 1 and think_output_list[1] != "":
                think_output = think_output_list[1].strip()
            print("="*30, "processed think", "="*30)
            print(think_output)
        
        # Prepare CFG for text
        cfg_text_past_key_values = copy.deepcopy(past_key_values)
        generation_input_cfg_text = self.model.prepare_vae_latent_cfg(
            curr_kvlens=newlens,
            curr_rope=new_rope, 
            image_sizes=[(h, w)], 
        )
        generation_input_cfg_text = self._move_inputs_to_device(generation_input_cfg_text, primary_device)
        
        # Prepare CFG for image
        cfg_img_past_key_values = NaiveCache(self.model.config.llm_config.num_hidden_layers)
        cfg_img_newlens = [0]
        cfg_img_new_rope = [0]
        
        # System prompt for CFG img
        generation_input_cfg_img, cfg_img_newlens, cfg_img_new_rope = self.model.prepare_prompts(
            curr_kvlens=cfg_img_newlens,
            curr_rope=cfg_img_new_rope, 
            prompts=[self.SYSTEM_PROMPT],
            tokenizer=self.tokenizer, 
            new_token_ids=self.new_token_ids,
        )
        generation_input_cfg_img = self._move_inputs_to_device(generation_input_cfg_img, primary_device)
        
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            cfg_img_past_key_values = self.model.forward_cache_update_text(cfg_img_past_key_values, **generation_input_cfg_img)
        
        # Add prompt for CFG img
        generation_input_cfg_img, cfg_img_newlens, cfg_img_new_rope = self.model.prepare_prompts(
            curr_kvlens=cfg_img_newlens,
            curr_rope=cfg_img_new_rope, 
            prompts=[prompt],
            tokenizer=self.tokenizer, 
            new_token_ids=self.new_token_ids,
        )
        generation_input_cfg_img = self._move_inputs_to_device(generation_input_cfg_img, primary_device)
        
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            cfg_img_past_key_values = self.model.forward_cache_update_text(cfg_img_past_key_values, **generation_input_cfg_img)
        
        # Add think_output for CFG img
        generation_input_cfg_img, cfg_img_newlens, cfg_img_new_rope = self.model.prepare_prompts(
            curr_kvlens=cfg_img_newlens,
            curr_rope=cfg_img_new_rope, 
            prompts=[think_output],
            tokenizer=self.tokenizer, 
            new_token_ids=self.new_token_ids,
        )
        generation_input_cfg_img = self._move_inputs_to_device(generation_input_cfg_img, primary_device)
        
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            cfg_img_past_key_values = self.model.forward_cache_update_text(cfg_img_past_key_values, **generation_input_cfg_img)
        
        generation_input_cfg_img = self.model.prepare_vae_latent_cfg(
            curr_kvlens=cfg_img_newlens,
            curr_rope=cfg_img_new_rope, 
            image_sizes=[(h, w)], 
        )
        generation_input_cfg_img = self._move_inputs_to_device(generation_input_cfg_img, primary_device)
        
        # Main generation path
        generation_input, newlens, new_rope = self.model.prepare_prompts(
            curr_kvlens=newlens,
            curr_rope=new_rope, 
            prompts=[prompt],
            tokenizer=self.tokenizer, 
            new_token_ids=self.new_token_ids,
        )
        generation_input = self._move_inputs_to_device(generation_input, primary_device)
        
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            past_key_values = self.model.forward_cache_update_text(past_key_values, **generation_input)
        
        # Add think_output
        generation_input, newlens, new_rope = self.model.prepare_prompts(
            curr_kvlens=newlens,
            curr_rope=new_rope, 
            prompts=[think_output],
            tokenizer=self.tokenizer, 
            new_token_ids=self.new_token_ids,
        )
        generation_input = self._move_inputs_to_device(generation_input, primary_device)
        
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            past_key_values = self.model.forward_cache_update_text(past_key_values, **generation_input)
        
        generation_input = self.model.prepare_vae_latent(
            curr_kvlens=newlens,
            curr_rope=new_rope,  
            image_sizes=[(h, w)], 
            new_token_ids=self.new_token_ids,
        )
        generation_input = self._move_inputs_to_device(generation_input, primary_device)
        
        # Generate image
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            unpacked_latent = self.model.generate_image(
                past_key_values=past_key_values,
                cfg_text_past_key_values=cfg_text_past_key_values,
                cfg_img_past_key_values=cfg_img_past_key_values,
                num_timesteps=num_timesteps,
                cfg_text_scale=cfg_text_scale,
                cfg_img_scale=cfg_img_scale,
                cfg_type=cfg_type,
                cfg_interval=cfg_interval,
                cfg_renorm_min=cfg_renorm_min,
                cfg_renorm_type=cfg_renorm_type,
                timestep_shift=timestep_shift,
                **generation_input,
                cfg_text_packed_position_ids=generation_input_cfg_text['cfg_packed_position_ids'],
                cfg_text_packed_query_indexes=generation_input_cfg_text['cfg_packed_query_indexes'],
                cfg_text_key_values_lens=generation_input_cfg_text['cfg_key_values_lens'],
                cfg_text_packed_key_value_indexes=generation_input_cfg_text['cfg_packed_key_value_indexes'],
                cfg_img_packed_position_ids=generation_input_cfg_img['cfg_packed_position_ids'],
                cfg_img_packed_query_indexes=generation_input_cfg_img['cfg_packed_query_indexes'],
                cfg_img_key_values_lens=generation_input_cfg_img['cfg_key_values_lens'],
                cfg_img_packed_key_value_indexes=generation_input_cfg_img['cfg_packed_key_value_indexes'],
            )

        # Decode image
        latent = unpacked_latent[0]
        latent = latent.reshape(1, h//16, w//16, 2, 2, 16)
        latent = torch.einsum("nhwpqc->nchpwq", latent)
        latent = latent.reshape(1, 16, h//8, w//8)
        latent = self.to_module_device(latent,self.vae_model)
        tmpimage = self.vae_model.decode(latent)
        tmpimage = ((tmpimage * 0.5 + 0.5).clamp(0, 1)[0].permute(1, 2, 0) * 255).to(torch.uint8).cpu().numpy()
        tmpimage = Image.fromarray(tmpimage)
        
        return tmpimage, think_output

    def edit_image(self, images, prompt, num_timesteps=50, 
                  cfg_text_scale=4.0, cfg_img_scale=2.0,
                  cfg_interval=[0, 1.0], cfg_renorm_min=0., 
                  cfg_type="serial_text_img", cfg_renorm_type="text_channel", 
                  timestep_shift=3.0, max_image_size=1024, min_image_size=512, img_size=None):
        """
        Edit image without thinking process
        
        Args:
            images (list): List of PIL Images to edit
            prompt (str): Editing instruction prompt
            num_timesteps (int): Number of diffusion timesteps
            cfg_text_scale (float): CFG scale for text guidance
            cfg_img_scale (float): CFG scale for image guidance
            cfg_interval (list): CFG interval
            cfg_renorm_min (float): CFG renormalization minimum
            cfg_type (str): CFG type
            cfg_renorm_type (str): CFG renormalization type
            timestep_shift (float): Timestep shift parameter
            max_image_size (int): Maximum output image size
            min_image_size (int): Minimum output image size
            img_size (tuple): Fixed output size (H, W), if None auto-calculate
            
        Returns:
            PIL.Image: Edited image
        """
        primary_device = self._get_primary_device()
        
        # Calculate output size
        h, w = self._calculate_output_size(images, max_image_size, min_image_size, img_size)
        
        past_key_values = NaiveCache(self.model.config.llm_config.num_hidden_layers)
        newlens, new_rope = [0], [0]

        # Process input images
        for image in images:
            # Add VAE
            generation_input, newlens, new_rope = self.model.prepare_vae_images(
                curr_kvlens=newlens,
                curr_rope=new_rope, 
                images=[image],
                transforms=self.vae_transform, 
                new_token_ids=self.new_token_ids,
            )
            generation_input = self._move_inputs_to_device(generation_input, primary_device)
            
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                past_key_values = self.model.forward_cache_update_vae(self.vae_model, past_key_values, **generation_input)

            # Add ViT
            generation_input, newlens, new_rope = self.model.prepare_vit_images(
                curr_kvlens=newlens,
                curr_rope=new_rope, 
                images=[image],
                transforms=self.vit_transform, 
                new_token_ids=self.new_token_ids,
            )
            generation_input = self._move_inputs_to_device(generation_input, primary_device)
            
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                past_key_values = self.model.forward_cache_update_vit(past_key_values, **generation_input)

        # CFG text
        cfg_text_past_key_values = copy.deepcopy(past_key_values)
        generation_input_cfg_text = self.model.prepare_vae_latent_cfg(
            curr_kvlens=newlens,
            curr_rope=new_rope, 
            image_sizes=[(h, w)], 
        )
        generation_input_cfg_text = self._move_inputs_to_device(generation_input_cfg_text, primary_device)
        
        # CFG img
        cfg_img_past_key_values = NaiveCache(self.model.config.llm_config.num_hidden_layers)
        cfg_img_newlens = [0]
        cfg_img_new_rope = [0]
        
        generation_input_cfg_img, cfg_img_newlens, cfg_img_new_rope = self.model.prepare_prompts(
            curr_kvlens=cfg_img_newlens,
            curr_rope=cfg_img_new_rope, 
            prompts=[prompt],
            tokenizer=self.tokenizer, 
            new_token_ids=self.new_token_ids,
        )
        generation_input_cfg_img = self._move_inputs_to_device(generation_input_cfg_img, primary_device)
        
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            cfg_img_past_key_values = self.model.forward_cache_update_text(cfg_img_past_key_values, **generation_input_cfg_img)
        
        generation_input_cfg_img = self.model.prepare_vae_latent_cfg(
            curr_kvlens=cfg_img_newlens,
            curr_rope=cfg_img_new_rope, 
            image_sizes=[(h, w)], 
        )
        generation_input_cfg_img = self._move_inputs_to_device(generation_input_cfg_img, primary_device)
        
        # Main generation path
        generation_input, newlens, new_rope = self.model.prepare_prompts(
            curr_kvlens=newlens,
            curr_rope=new_rope, 
            prompts=[prompt],
            tokenizer=self.tokenizer, 
            new_token_ids=self.new_token_ids,
        )
        generation_input = self._move_inputs_to_device(generation_input, primary_device)
        
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            past_key_values = self.model.forward_cache_update_text(past_key_values, **generation_input)
        
        generation_input = self.model.prepare_vae_latent(
            curr_kvlens=newlens,
            curr_rope=new_rope,  
            image_sizes=[(h, w)], 
            new_token_ids=self.new_token_ids,
        )
        generation_input = self._move_inputs_to_device(generation_input, primary_device)
        
        # Generate image
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            unpacked_latent = self.model.generate_image(
                past_key_values=past_key_values,
                cfg_text_past_key_values=cfg_text_past_key_values,
                cfg_img_past_key_values=cfg_img_past_key_values,
                num_timesteps=num_timesteps,
                cfg_text_scale=cfg_text_scale,
                cfg_img_scale=cfg_img_scale,
                cfg_type=cfg_type,
                cfg_interval=cfg_interval,
                cfg_renorm_min=cfg_renorm_min,
                cfg_renorm_type=cfg_renorm_type,
                timestep_shift=timestep_shift,
                **generation_input,
                cfg_text_packed_position_ids=generation_input_cfg_text['cfg_packed_position_ids'],
                cfg_text_packed_query_indexes=generation_input_cfg_text['cfg_packed_query_indexes'],
                cfg_text_key_values_lens=generation_input_cfg_text['cfg_key_values_lens'],
                cfg_text_packed_key_value_indexes=generation_input_cfg_text['cfg_packed_key_value_indexes'],
                cfg_img_packed_position_ids=generation_input_cfg_img['cfg_packed_position_ids'],
                cfg_img_packed_query_indexes=generation_input_cfg_img['cfg_packed_query_indexes'],
                cfg_img_key_values_lens=generation_input_cfg_img['cfg_key_values_lens'],
                cfg_img_packed_key_value_indexes=generation_input_cfg_img['cfg_packed_key_value_indexes'],
            )

        # Decode image
        latent = unpacked_latent[0]
        latent = latent.reshape(1, h//16, w//16, 2, 2, 16)
        latent = torch.einsum("nhwpqc->nchpwq", latent)
        latent = latent.reshape(1, 16, h//8, w//8)
        
        latent = self.to_module_device(latent,self.vae_model)
        tmpimage = self.vae_model.decode(latent)
        tmpimage = ((tmpimage * 0.5 + 0.5).clamp(0, 1)[0].permute(1, 2, 0) * 255).to(torch.uint8).cpu().numpy()
        tmpimage = Image.fromarray(tmpimage)

        return tmpimage


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Edit images using Bagel model with Accelerate.")
    parser.add_argument("--model_path", type=str, default='../BAGEL-7B-MoT')
    parser.add_argument("--max_memory_per_gpu", type=str, default="24GB", help="Maximum memory per GPU")
    parser.add_argument("--input_image", type=str, default='../images/scene/word-scene-text-editing-en-input.jpg')
    parser.add_argument("--output_path", type=str, default="edited_output.png")
    parser.add_argument("--prompt", type=str, required=True, help="Editing instruction prompt")
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--cfg_text_scale", type=float, default=4.0, help="CFG text scale")
    parser.add_argument("--cfg_img_scale", type=float, default=2.0, help="CFG image scale")
    parser.add_argument("--num_timesteps", type=int, default=50, help="Number of timesteps")
    
    args = parser.parse_args()
    
    try:
        # 初始化图像编辑器
        editor = BagelImageEditorAccelerate(model_path=args.model_path, max_memory_per_gpu=args.max_memory_per_gpu)

        input_image = pil_img2rgb(Image.open(args.input_image))
        images = [input_image]

        if args.think:
            edited_image, thinking = editor.edit_image_with_thinking(
                images=images,
                prompt=args.prompt,
                cfg_text_scale=args.cfg_text_scale,
                cfg_img_scale=args.cfg_img_scale,
                num_timesteps=args.num_timesteps
            )
            print("Thinking process:", thinking)
            with open(args.output_path.replace(".png", "_thinking.txt"), "w") as f:
                f.write(thinking)
        else:
            edited_image = editor.edit_image(
                images=images,
                prompt=args.prompt,
                cfg_text_scale=args.cfg_text_scale,
                cfg_img_scale=args.cfg_img_scale,
                num_timesteps=args.num_timesteps
            )
        
        # 保存编辑后的图像
        edited_image.save(args.output_path)
        print(f"Edited image saved to {args.output_path}")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()