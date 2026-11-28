"""общие параметры генерации для generate_before.py и generate_after.py."""

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"

SEED = 42
NUM_INFERENCE_STEPS = 30
GUIDANCE_SCALE = 7.5
HEIGHT = 512
WIDTH = 512

PROMPTS = [
    "Watercolor painting, a dog running on the beach, soft pastel colors",
    "Digital illustration, a boy playing in the snow, bright lighting",
    "Traditional oil painting, children playing in a park",
    "Fantasy scene, a dog jumping through a glowing magical hoop",
    "Close-up photo, a brown dog with a ball in its mouth",
    "A man riding a bicycle down the street in soft morning light",
    "Photograph of a skier jumping high above the mountains",
    "Two girls playing on a trampoline, cinematic lighting",
    "A group of people walking in a city street at night",
    "A surfer riding a big wave at sunset",
    "A woman reading a book on a park bench, vintage style",
    "A skateboarder performing a trick in mid-air, sports photography",
]
