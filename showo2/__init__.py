import os
os.environ["TOKENIZERS_PARALLELISM"] = "true"
from PIL import Image
import torch
from .models import Showo2Qwen2_5, omni_attn_mask, omni_attn_mask_naive
from .models.misc import get_text_tokenizer, prepare_gen_input
from .utils import get_config, flatten_omega_conf, denorm, get_hyper_params, path_to_llm_name, load_state_dict
from .transport import Sampler, create_transport
from torch.nn.attention.flex_attention import flex_attention, create_block_mask
from transformers import AutoFeatureExtractor
from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
from omegaconf import OmegaConf

if torch.cuda.is_available():
    flex_attention = torch.compile(flex_attention)

config = OmegaConf.load('your/path/to/configs/showo2_7b_demo_432x432.yaml')
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if config.model.weight_type == "bfloat16":
    weight_type = torch.bfloat16
elif config.model.weight_type == "float32":
    weight_type = torch.float32
else:
    raise NotImplementedError

if config.model.vae_model.type == 'wan21':
    from .models import WanVAE
    vae_model = WanVAE(vae_pth=config.model.vae_model.pretrained_model_path, dtype=weight_type, device=device)
else:
    raise NotImplementedError

# Initialize Show-o model
text_tokenizer, showo_token_ids = get_text_tokenizer(config.model.showo.llm_model_path, add_showo_tokens=True, return_showo_token_ids=True, llm_name=path_to_llm_name[config.model.showo.llm_model_path])
config.model.showo.llm_vocab_size = len(text_tokenizer)

if config.model.showo.load_from_showo:
    model = Showo2Qwen2_5.from_pretrained(config.model.showo.pretrained_model_path, use_safetensors=False).to(device)
else:
    model = Showo2Qwen2_5(**config.model.showo).to(device)
    state_dict = load_state_dict(config.model_path)
    model.load_state_dict(state_dict)

model.to(weight_type)
model.eval()

processor = AutoFeatureExtractor.from_pretrained("your/path/to/stable-diffusion-safety-checker")
safety_checker = StableDiffusionSafetyChecker.from_pretrained("your/path/to/stable-diffusion-safety-checker")

if config.model.showo.add_time_embeds:
    config.dataset.preprocessing.num_t2i_image_tokens += 1
    config.dataset.preprocessing.num_mmu_image_tokens += 1
    config.dataset.preprocessing.num_video_tokens += 1

num_t2i_image_tokens, num_mmu_image_tokens, num_video_tokens, max_seq_len, max_text_len, image_latent_dim, patch_size, latent_width, latent_height, pad_id, bos_id, eos_id, boi_id, eoi_id, bov_id, eov_id, img_pad_id, vid_pad_id, guidance_scale \
    = get_hyper_params(config, text_tokenizer, showo_token_ids)

batch_size = 1
guidance_scale = 7.5
config.transport.num_inference_steps = 50
if config.get("validation_prompts_file", None) is not None:
    validation_prompts_file = config.validation_prompts_file

transport = create_transport(
    path_type=config.transport.path_type,
    prediction=config.transport.prediction,
    loss_weight=config.transport.loss_weight,
    train_eps=config.transport.train_eps,
    sample_eps=config.transport.sample_eps,
    snr_type=config.transport.snr_type,
    do_shift=config.transport.do_shift,
    seq_len=num_t2i_image_tokens,
)

sampler = Sampler(transport)

def showo2_generate_func(input_prompt):
    prompts = [input_prompt]

    batch_text_tokens, batch_text_tokens_null, batch_modality_positions, batch_modality_positions_null = \
        prepare_gen_input(prompts, text_tokenizer, num_t2i_image_tokens, bos_id, eos_id, boi_id, eoi_id, pad_id, img_pad_id, max_text_len, device)

    z = torch.randn((len(prompts), image_latent_dim, latent_height * patch_size, latent_width * patch_size)).to(torch.bfloat16).to(device)

    if guidance_scale > 0:
        z = torch.cat([z, z], dim=0)
        text_tokens = torch.cat([batch_text_tokens, batch_text_tokens_null], dim=0)
        modality_positions = torch.cat([batch_modality_positions, batch_modality_positions_null], dim=0)
        block_mask = omni_attn_mask_naive(text_tokens.size(0), max_seq_len, modality_positions, device).to(weight_type)
    else:
        text_tokens = batch_text_tokens
        modality_positions = batch_modality_positions
        block_mask = omni_attn_mask_naive(text_tokens.size(0), max_seq_len, modality_positions, device).to(weight_type)

    model_kwargs = dict(
        text_tokens=text_tokens,
        attention_mask=block_mask,
        modality_positions=modality_positions,
        output_hidden_states=True,
        max_seq_len=max_seq_len,
        guidance_scale=guidance_scale
    )

    sample_fn = sampler.sample_ode(
        sampling_method=config.transport.sampling_method,
        num_steps=config.transport.num_inference_steps,
        atol=config.transport.atol,
        rtol=config.transport.rtol,
        reverse=config.transport.reverse,
        time_shifting_factor=config.transport.time_shifting_factor
    )
    samples = sample_fn(z, model.t2i_generate, **model_kwargs)[-1]
    samples = torch.chunk(samples, 2)[0]

    if config.model.vae_model.type == 'wan21':
        samples = samples.unsqueeze(2)
        images = vae_model.batch_decode(samples)
        images = images.squeeze(2)
    else:
        raise NotImplementedError

    # Convert to PIL images
    images = denorm(images)
    pil_images = [Image.fromarray(image) for image in images]
    return pil_images[0]

showo2_edit_func = None