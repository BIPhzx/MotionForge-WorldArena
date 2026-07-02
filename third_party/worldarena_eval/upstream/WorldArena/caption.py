import torch
import sys

import os
from  tqdm import tqdm
import hashlib
import requests

from IPython.display import Markdown, display
import numpy as np
from PIL import Image
import decord
from decord import VideoReader, cpu
from .utils import load_dimension_info

import time
import json
import json_repair
from pathlib import Path


def _sample_video_frames(video_path, num_frames=8):
    path = Path(video_path)
    if path.is_dir():
        image_files = sorted(
            p for p in path.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if not image_files:
            return []
        if len(image_files) <= num_frames:
            selected = image_files
        else:
            indices = [int(i * len(image_files) / num_frames) for i in range(num_frames)]
            selected = [image_files[min(i, len(image_files) - 1)] for i in indices]
        return [Image.open(p).convert("RGB") for p in selected]

    import cv2

    frames = []
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return frames
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return frames
    if total_frames <= num_frames:
        indices = list(range(total_frames))
    else:
        indices = [int(i * total_frames / num_frames) for i in range(num_frames)]
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(frame))
    cap.release()
    return frames


def inference(model, processor, video_path, prompt, max_new_tokens=96, num_frames=4):
    frames = _sample_video_frames(video_path, num_frames=num_frames)
    if not frames:
        return "Error: no frames"

    messages = [{
        "role": "user",
        "content": [
            *[{"type": "image", "image": img} for img in frames],
            {"type": "text", "text": prompt},
        ],
    }]

    try:
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        if "pixel_values" not in inputs:
            image_inputs = processor(images=frames, return_tensors="pt")
            inputs["pixel_values"] = image_inputs.pixel_values
        if "attention_mask" not in inputs:
            inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=processor.tokenizer.eos_token_id,
            pad_token_id=processor.tokenizer.eos_token_id,
        )
        input_len = inputs["input_ids"].shape[1]
        generated_ids = outputs[:, input_len:]
        output_text = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )
    except Exception as e:
        print(f"Error: {str(e)}")
        output_text = ["Error: " + str(e)]

    return output_text[0]


def prepare_prompt(video_path):
   
   prompt = """
   Analyze the sampled frames from a robot manipulation video.
   Return only a valid JSON object with exactly these keys:
   {
     "General": "One concise sentence describing the robot, objects, and visible task outcome.",
     "Events": [],
     "Logical_Constraints": "",
     "Overall_Constraints": true
   }
   Do not add markdown or any text outside the JSON.
   """

   return prompt



def caption_reference(
                        model_name,
                        model_path,
                        video_folder_root,
                        save_path,
                        **kwargs
                        ):

    # Delay heavy imports so other dimensions can run without Qwen dependencies
    from transformers import AutoProcessor, AutoModelForCausalLM
    try:
        from transformers import Qwen3VLForConditionalGeneration as QwenVLClass
        qwen_cls = QwenVLClass
        qwen_kwargs = {}
    except ImportError:
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration as QwenVLClass
            qwen_cls = QwenVLClass
            qwen_kwargs = {}
        except ImportError:
            # Fallback to generic loader with remote code when class is absent
            qwen_cls = AutoModelForCausalLM
            qwen_kwargs = {"trust_remote_code": True}

    model = qwen_cls.from_pretrained(
        model_path,
        torch_dtype="auto",
        device_map="auto",
        **qwen_kwargs,
    ).eval()

    processor = AutoProcessor.from_pretrained(model_path)

    if not os.path.exists(save_path):
        os.makedirs(save_path)


    json_file_name = f"{model_name}_caption_responses.json"
    json_file_name = os.path.join(save_path, json_file_name)

    if not os.path.exists(json_file_name):

        all_mp4_files = load_dimension_info(video_folder_root, dimension='semantic_alignment')


        all_responses = {}
        for mp4_file in tqdm(all_mp4_files):

            prompt = prepare_prompt(mp4_file)
            try:
                response = json_repair.loads(inference(model, processor, mp4_file, prompt))
            except Exception as e:
                print(f"Error: {str(e)}")
                response = "Error: " + str(e)

            parts = mp4_file.split('/')
            model_dataset = f"{model_name}_dataset"
            try:
                start_index = parts.index(model_dataset)+1
                video_index = parts.index('video')
                selected_parts = parts[start_index:video_index]
                mp4_file_name = "_".join([model_dataset] + selected_parts)
            except ValueError:
                mp4_file_name = "error_in_filename_construction"

            all_responses[mp4_file_name] = response
            
        # save to json file
        with open(json_file_name, 'w') as f:
            json.dump(all_responses, f, indent=4)

    else:
        return
