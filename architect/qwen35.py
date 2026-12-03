"""Qwen3.5 vision-language files (VisionPsy2-850M) through ComfyUI core's own Qwen3.5 text encoder.

The file is a Comfy text-encoder checkpoint whose ``layout_ai_vlm`` manifest says ``qwen35_vl``; core detects the
architecture from its keys, reads the tokenizer from its metadata and runs native INT8 ConvRot layers. The model
lives for one call and is unloaded through model management.
"""

import json
import time

import numpy as np
import torch
from PIL import Image
from safetensors import SafetensorError, safe_open

import comfy.model_management as mm
import comfy.sd
import folder_paths

REQUIRED_KEYS = ("model.language_model.layers.0.linear_attn.A_log", "model.visual.merger.linear_fc2.weight")


def is_qwen35_vl(path):
    try:
        with safe_open(path, framework="pt", device="cpu") as reader:
            keys = set(reader.keys())
            manifest = json.loads((reader.metadata() or {}).get("layout_ai_vlm", "{}"))
    except (ValueError, OSError, SafetensorError):
        return False
    return isinstance(manifest, dict) and manifest.get("kind") == "qwen35_vl" and all(k in keys for k in REQUIRED_KEYS)


def load(path):
    with safe_open(path, framework="pt", device="cpu") as reader:
        keys = set(reader.keys())
    # An untied INT8 head keeps the embedding lookup in BF16; core's 0.8B config ties it, so switch it on here.
    options = {"qwen35_08b_model_config": {"lm_head": True}} if "lm_head.weight" in keys else {}
    clip = comfy.sd.load_clip(ckpt_paths=[str(path)], model_options=options,
                              embedding_directory=folder_paths.get_folder_paths("embeddings"))
    return clip, sum(1 for key in keys if key.endswith(".comfy_quant"))


def generate(clip, text, image=None, max_pixels=512 * 512, max_new_tokens=512, seed=0, temperature=0.0):
    """One chat turn, thinking off; the image is scaled to ``max_pixels`` with sides a multiple of 32
    (16 px patches merged 2x2). Returns (text, metrics)."""
    started = time.perf_counter()
    images = []
    if image is not None:
        scale = min(1.0, (max_pixels / (image.width * image.height)) ** 0.5)
        size = (max(32, round(image.width * scale / 32) * 32), max(32, round(image.height * scale / 32) * 32))
        pixels = np.asarray(image.convert("RGB").resize(size, Image.LANCZOS), dtype=np.float32) / 255.0
        images = [torch.from_numpy(pixels)[None]]
    tokens = clip.tokenize(text, images=images, thinking=False, min_length=1)
    sampling = ({"do_sample": True, "temperature": float(temperature), "top_p": 0.9, "top_k": 40}
                if temperature > 0 else {"do_sample": False, "temperature": 1.0, "top_p": 1.0, "top_k": 0})
    prepared = time.perf_counter()
    ids = clip.generate(tokens, max_length=int(max_new_tokens), repetition_penalty=1.0, seed=int(seed), mtp=False,
                        **sampling)
    mm.throw_exception_if_processing_interrupted()
    seconds = time.perf_counter() - prepared
    return clip.decode(ids).strip(), {"prepare_seconds": prepared - started, "generate_seconds": seconds,
                                      "generated_tokens": len(ids), "model_family": "qwen35_vl",
                                      "tokens_per_second": round(len(ids) / seconds, 1) if seconds > 0 else None}
