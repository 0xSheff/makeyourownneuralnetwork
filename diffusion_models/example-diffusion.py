import torch
from diffusers import StableDiffusionPipeline, LCMScheduler


def generate_image_cpu(
    prompt: str,
    output_path: str = "output_lcm_sd15_cpu.png",
    negative_prompt: str = "blurry, low quality, distorted, bad anatomy",
    seed: int = 42,
    num_inference_steps: int = 4,
    guidance_scale: float = 1.0,
    width: int = 512,
    height: int = 512,
):
    """
    Generate an image on CPU using Stable Diffusion 1.5 + LCM-LoRA.

    This is intended for experimentation on machines without GPU.
    It will be much slower than GPU inference.
    """

    base_model_id = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    lcm_lora_id = "latent-consistency/lcm-lora-sdv1-5"

    print("Loading Stable Diffusion 1.5 pipeline...")

    pipe = StableDiffusionPipeline.from_pretrained(
        base_model_id,
        torch_dtype=torch.float32,
    )

    print("Loading LCM-LoRA weights...")

    pipe.load_lora_weights(lcm_lora_id)

    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)

    pipe.to("cpu")

    # Helps reduce RAM usage on CPU
    pipe.enable_attention_slicing()

    generator = torch.Generator(device="cpu").manual_seed(seed)

    print("Generating image...")

    image = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        width=width,
        height=height,
        generator=generator,
        return_dict=True,
    ).images[0]

    image.save(output_path)

    print(f"Image saved to: {output_path}")


if __name__ == "__main__":
    prompt = (
        "a steampunk pocket watch with tiny plants growing inside it, "
        "realistic, macro photography, golden lighting"
    )

    generate_image_cpu(
        prompt=prompt,
        output_path="steampunk_watch_lcm.png",
        num_inference_steps=4,
        guidance_scale=1.2,
        seed=123,
    )