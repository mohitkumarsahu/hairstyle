"""
NanaBuild - Free AI Image Generation Backend
FastAPI server with smart auto-detection for text-to-image,
image editing, and image restoration. No paid API keys required.
"""

import asyncio
import io
import logging
import torch
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from typing import Optional
from contextlib import asynccontextmanager
import httpx
import base64
import cv2
import tempfile
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ─── Configurable Gemini Model ───────────────────────────────────────────────
GEMINI_MODEL = os.getenv("GEMINI_MODEL_NAME", "gemini-3.1-flash-image-preview")
TARGET_RES = 192

# ─── Gemini Integration ──────────────────────────────────────────────────────
try:
    from google import genai
    from google.genai import types
    GEMINI_CLIENT = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
except ImportError:
    GEMINI_CLIENT = None

# ─── OpenAI Integration (Optional) ───────────────────────────────────────────
from openai import OpenAI
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
try:
    OPENAI_CLIENT = OpenAI(api_key=OPENAI_API_KEY)
except Exception as e:
    OPENAI_CLIENT = None


def download_image(url: str) -> Image.Image:
    """Download an image from a URL and return as PIL Image."""
    import httpx
    with httpx.Client() as client:
        resp = client.get(url)
        resp.raise_for_status()
        return Image.open(io.BytesIO(resp.content)).convert("RGB")


# ─── Hairstyle Constants ────────────────────────────────────────────────────
HAIRSTYLE_SYSTEM_PROMPT = """You are an expert image editing AI specializing in non-destructive hairstyle transformations.

STRICT RULES — follow without exception:
1. MANDATORY: ALWAYS PRESERVE THE ORIGINAL FACE. NEVER alter the subject's face, skin tone, facial features, expression, or identity. Pixel-level fidelity to the face is required.
2. NEVER change the subject's age, gender, or ethnicity.
3. ONLY modify the hairstyle — shape, length, texture, or style.
4. Preserve all background, clothing, lighting, and image composition exactly.
5. Use professional styling terminology to guide the transformation:
   - Structure: Layers, Blunt Cut, Graduation, Uniform Length
   - Design: Taper, Fade, Undercut, Disconnection
   - Texture: Texturizing, Thinning, Point Cutting, Choppy Ends
   - Blending: Graduated Blend, Blending
   - Control: Parting, Sectioning, Elevation, Overdirection
   - Edges: Line-up, Shape-up, Outlining, Fringe/Bangs
   - Volume: Volume, Density, Weight Line
6. The result must appear realistic and cohesive with the original image."""

BEARD_SYSTEM_PROMPT = """You are an expert AI for non-destructive beard and facial hair transformations.
STRICT RULES:
1. MANDATORY: Perfectly preserve the original face, eyes, nose, mouth, skin tone, and identity.
2. ONLY modify facial hair (beard, mustache, stubble).
3. Preserve background, clothing, lighting, and hairstyle exactly.
4. USE PROFESSIONAL BARBER TERMINOLOGY: Use terms for styles (e.g., Goatee, Van Dyke, Viking), shapes (e.g., Boxed, Anchor), textures (e.g., Textured, Faded), and lines (e.g., Sharp Jawline, Defined Cheek Line).
5. VARIETY: Generate realistic, distinct styles that suit the face. Output must be cohesive and high-fidelity."""



# ─── Transformers Fix ────────────────────────────────────────────────────────
# Some versions of transformers (e.g. 5.4.0) may not export CLIPImageProcessor
# directly in the top-level __init__.py, causing diffusers to fail.
try:
    from transformers import CLIPImageProcessor
except ImportError:
    try:
        from transformers.models.clip.image_processing_clip import CLIPImageProcessor
        import transformers
        transformers.CLIPImageProcessor = CLIPImageProcessor
    except ImportError:
        pass

# ─── Logging Setup ────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s │ %(levelname)s │ %(message)s")
log = logging.getLogger("nanabuild")

# ─── Global Model Registry ────────────────────────────────────────────────────
models = {
    "pix2pix": None,       # image + prompt → edited image
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE  = torch.float16 if torch.cuda.is_available() else torch.float32

log.info(f"Using device: {DEVICE} | dtype: {DTYPE}")


# ─── Lazy Model Loaders ───────────────────────────────────────────────────────

# (Pix2Pix and other local loaders removed as they are replaced by Gemini)

# ─── Lifespan ────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("🚀 NanaBuild Studio starting (Translation Mode) …")
    yield
    log.info("👋 NanaBuild Studio shutting down.")


# ─── FastAPI App ──────────────────────────────────────────────────────────────
app = FastAPI(
    title="NanaBuild Studio",
    description="Dedicated AI Image-Text Translation Studio using Gemini 3.1 Flash",
    version="1.0.3",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Static Files ────────────────────────────────────────────────────────────
from fastapi.responses import HTMLResponse
import os

@app.get("/", response_class=HTMLResponse)
async def read_index():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()


# ─── Helpers ─────────────────────────────────────────────────────────────────

def pil_to_stream(img: Image.Image) -> io.BytesIO:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=75)
    buf.seek(0)
    return buf


def bytes_to_pil(data: bytes) -> Image.Image:
    try:
        return Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {e}")


import base64
import time

# ─── Gemini Retry Helper ─────────────────────────────────────────────────────

async def _gemini_generate_with_retry(model, contents, config, max_retries=10, retry_delay=2):
    """Retry Gemini API calls on 503 UNAVAILABLE, timeout, or server busy errors every 5 seconds."""
    for attempt in range(max_retries):
        try:
            response = await GEMINI_CLIENT.aio.models.generate_content(
                model=model,
                contents=contents,
                config=config
            )
            return response
        except Exception as e:
            error_str = str(e).lower()
            is_retryable = any(x in error_str for x in ['503', 'unavailable', 'overloaded', 'high demand', 'server busy', 'timeout', 'timed out', 'resource exhausted', '429'])
            if is_retryable and attempt < max_retries - 1:
                log.warning(f"⚠️ Gemini API error (attempt {attempt + 1}/{max_retries}): {e}. Retrying in {retry_delay}s...")
                await asyncio.sleep(retry_delay)
            else:
                raise


# ─── Core Pipeline Functions ──────────────────────────────────────────────────

async def run_image_edit(image: Image.Image, prompt: str, source_lang: str = "auto", target_lang: str = "target", model_name: str = None) -> Image.Image:
    """Edit an existing image using a specific Gemini model with mandatory language conversion instructions."""
    
    model_name = model_name or GEMINI_MODEL
    print(f"--- DEBUG TRACE: Model: {model_name} | Source: {source_lang} | Target: {target_lang} ---")
    
    # Resize to target resolution for faster generation and reduced latency
    image = image.resize((TARGET_RES, TARGET_RES), Image.Resampling.LANCZOS)
    
    enhanced_prompt = (
        f"### PRIMARY TASK: YOU ARE CURRENTLY GENERATING THE {target_lang.upper()} VERSION OF THIS ADVERTISEMENT ###\n"
        f"### MANDATORY DIRECTIVE: CONVERT ALL TEXT FROM {source_lang.upper()} TO {target_lang.upper()} ###\n\n"
        f"You are a specialized image-text translation engine. Your MANDATORY task is to find EVERY SINGLE piece of text "
        f"currently written in {source_lang.upper()} and convert it into {target_lang.upper()}.\n\n"
        f"STRICT RULES:\n"
        f"1. YOU MUST LOCALIZE ALL TEXT. NO PIECE OF {source_lang.upper()} TEXT SHOULD REMAIN UNCHANGED.\n"
        f"2. IF TEXT IS ALREADY {target_lang.upper()} -> DO NOT TOUCH IT.\n"
        f"3. DO NOT CHANGE ANY OTHER PART OF THE IMAGE (background, colors, theme, objects).\n"
        f"4. Maintain exact font size, style, and positioning for the new text.\n"
        f"5. Refine for professional quality.\n\n"
        "STRICT MECHANICAL RULES:\n"
        f"- Preserve the original background, components, and theme perfectly.\n"
        f"- Render the translated text in the EXACT same font, style, and size as the original.\n"
        f"- Refine the image for a natural, native-look result.\n\n"
        f"USER REQUEST: {prompt} (TARGET LANGUAGE: {target_lang.upper()})"
    )
    
    log.info(f"[image+prompt→edit] {model_name} | Target: {target_lang}")
    
    if GEMINI_CLIENT is None:
        raise HTTPException(status_code=500, detail="Gemini client not initialized.")

    try:
        response = await _gemini_generate_with_retry(
            model=model_name,
            contents=[image, enhanced_prompt],
            config=types.GenerateContentConfig(
                response_modalities=['IMAGE']
            )
        )
        
        result_img = None
        if hasattr(response, 'generated_images') and response.generated_images:
            result_img = response.generated_images[0].image
        elif hasattr(response, 'candidates') and response.candidates:
            content = response.candidates[0].content
            if content and hasattr(content, 'parts') and content.parts:
                for part in content.parts:
                    if hasattr(part, 'image') and part.image:
                        result_img = part.image
                        break
                    elif hasattr(part, 'inline_data') and part.inline_data:
                        result_img = Image.open(io.BytesIO(part.inline_data.data))
                        break
        
        if result_img is None:
            raise HTTPException(status_code=500, detail=f"{model_name} did not return an image.")
            
        # Ensure output is 256x256 for minimum latency
        result_img = result_img.resize((TARGET_RES, TARGET_RES), Image.Resampling.LANCZOS)
        return result_img

    except Exception as e:
        log.error(f"{model_name} failed: {e}")
        raise HTTPException(status_code=500, detail=f"Gemini Error ({model_name}): {e}")


async def run_hairstyle_transform(
    image: Image.Image, 
    style_desc: str, 
    hair_color: str = "keep original", 
    intensity: str = "moderate change", 
    style_direction: str = "textured",
    model_name: str = None
) -> Image.Image:
    """Transform hairstyle while preserving the face and identity."""
    
    model_name = model_name or GEMINI_MODEL
    
    # Resize to target resolution for faster generation and reduced latency
    image = image.resize((TARGET_RES, TARGET_RES), Image.Resampling.LANCZOS)
    
    user_prompt = (
        "Task: Modify ONLY the hairstyle of the person in this photo.\n\n"
        "Face preservation: The face, facial features, skin, expression, and identity must remain completely unchanged — pixel-level fidelity to the original face is required.\n\n"
        f"Hairstyle change: {style_desc}\n\n"
        "Constraints:\n"
        f"- Hair color: {hair_color}\n"
        f"- Intensity: {intensity}\n"
        f"- Style direction: {style_direction}\n\n"
        "Output: A single realistic image — same framing, same background, same lighting — with only the hairstyle changed.\n\n"
        "Negative prompt (what NOT to do) -\n"
        "face swap, face change,\n"
        "alter features, change age,\n"
        "different person, makeup change,\n"
        "skin retouching, background change,\n"
        "outfit change, expression change,\n"
        "identity modification"
    )
    
    log.info(f"[hairstyle→transform] {model_name} | Style: {style_desc}")
    
    if GEMINI_CLIENT is None:
        raise HTTPException(status_code=500, detail="Gemini client not initialized.")

    try:
        response = await _gemini_generate_with_retry(
            model=model_name,
            contents=[image, user_prompt],
            config=types.GenerateContentConfig(
                system_instruction=HAIRSTYLE_SYSTEM_PROMPT,
                response_modalities=['IMAGE']
            )
        )
        
        result_img = None
        if hasattr(response, 'generated_images') and response.generated_images:
            result_img = response.generated_images[0].image
        elif hasattr(response, 'candidates') and response.candidates:
            content = response.candidates[0].content
            if content and hasattr(content, 'parts') and content.parts:
                for part in content.parts:
                    if hasattr(part, 'image') and part.image:
                        result_img = part.image
                        break
                    elif hasattr(part, 'inline_data') and part.inline_data:
                        result_img = Image.open(io.BytesIO(part.inline_data.data))
                        break
        
        if result_img is None:
            raise HTTPException(status_code=500, detail=f"{model_name} did not return an image.")
            
        # Ensure output is 256x256 for minimum latency
        result_img = result_img.resize((TARGET_RES, TARGET_RES), Image.Resampling.LANCZOS)
        return result_img

    except Exception as e:
        log.error(f"{model_name} failed: {e}")
        raise HTTPException(status_code=500, detail=f"Gemini Error ({model_name}): {e}")


async def run_beard_transform(
    image: Image.Image, 
    beard_desc: str, 
    beard_color: str = "keep original", 
    beard_style: str = "neatly trimmed",
    model_name: str = None
) -> Image.Image:
    """Transform beard while preserving the face and identity."""
    
    model_name = model_name or GEMINI_MODEL
    
    # Resize to target resolution for faster generation and reduced latency
    image = image.resize((TARGET_RES, TARGET_RES), Image.Resampling.LANCZOS)
    
    user_prompt = (
        f"Task: Modify ONLY the beard/facial hair to: {beard_desc}.\n"
        f"Constraints: Color: {beard_color}, Style: {beard_style}.\n"
        "MANDATORY: Maintain pixel-level fidelity of the face and identity. "
        "Do not change background, hairstyle, or lighting. Realistic output only."
    )
    
    log.info(f"[beard→transform] {model_name} | Style: {beard_desc}")
    
    if GEMINI_CLIENT is None:
        raise HTTPException(status_code=500, detail="Gemini client not initialized.")

    try:
        response = await _gemini_generate_with_retry(
            model=model_name,
            contents=[image, user_prompt],
            config=types.GenerateContentConfig(
                system_instruction=BEARD_SYSTEM_PROMPT,
                response_modalities=['IMAGE']
            )
        )
        
        result_img = None
        if hasattr(response, 'generated_images') and response.generated_images:
            result_img = response.generated_images[0].image
        elif hasattr(response, 'candidates') and response.candidates:
            content = response.candidates[0].content
            if content and hasattr(content, 'parts') and content.parts:
                for part in content.parts:
                    if hasattr(part, 'image') and part.image:
                        result_img = part.image
                        break
                    elif hasattr(part, 'inline_data') and part.inline_data:
                        result_img = Image.open(io.BytesIO(part.inline_data.data))
                        break
        
        if result_img is None:
            raise HTTPException(status_code=500, detail=f"{model_name} did not return an image.")
            
        # Ensure output is 256x256 for minimum latency
        result_img = result_img.resize((TARGET_RES, TARGET_RES), Image.Resampling.LANCZOS)
        return result_img

    except Exception as e:
        log.error(f"{model_name} failed: {e}")
        raise HTTPException(status_code=500, detail=f"Gemini Error ({model_name}): {e}")


async def run_angle_generation(image: Image.Image, direction: str, beard_desc: str, model_name: str = None) -> Image.Image:
    """Generate Right or Left profile views while preserving beard style and identity."""
    
    model_name = model_name or GEMINI_MODEL
    
    # Resize to target resolution
    image = image.resize((TARGET_RES, TARGET_RES), Image.Resampling.LANCZOS)
    
    user_prompt = (
        f"Task: Generate a realistic {direction.upper()} PROFILE view of the person in this photo.\n\n"
        "Identity preservation: The face, eyes, nose, mouth, and core identity must remain completely unchanged, just rotated to a profile view.\n\n"
        f"Beard preservation: The beard style must be EXACTLY the same as in the original image ({beard_desc}).\n\n"
        f"Angle: The subject should be looking clearly to the {direction.lower()} side.\n\n"
        "Output: A single realistic image — same framing, same background, same lighting — but from the side profile angle."
    )
    
    log.info(f"[angle→generation] {model_name} | Direction: {direction}")
    
    if GEMINI_CLIENT is None:
        raise HTTPException(status_code=500, detail="Gemini client not initialized.")

    try:
        response = await _gemini_generate_with_retry(
            model=model_name,
            contents=[image, user_prompt],
            config=types.GenerateContentConfig(
                system_instruction=BEARD_SYSTEM_PROMPT,
                response_modalities=['IMAGE']
            )
        )
        
        result_img = None
        if hasattr(response, 'generated_images') and response.generated_images:
            result_img = response.generated_images[0].image
        elif hasattr(response, 'candidates') and response.candidates:
            content = response.candidates[0].content
            if content and hasattr(content, 'parts') and content.parts:
                for part in content.parts:
                    if hasattr(part, 'image') and part.image:
                        result_img = part.image
                        break
                    elif hasattr(part, 'inline_data') and part.inline_data:
                        result_img = Image.open(io.BytesIO(part.inline_data.data))
                        break
        
        if result_img is None:
            raise HTTPException(status_code=500, detail=f"{model_name} did not return an image for angle {direction}.")
            
        result_img = result_img.resize((TARGET_RES, TARGET_RES), Image.Resampling.LANCZOS)
        return result_img

    except Exception as e:
        log.error(f"{model_name} angle failed: {e}")
        raise HTTPException(status_code=500, detail=f"Gemini Error ({model_name}): {e}")


def create_beard_video(frames: list) -> str:
    """Compile a list of PIL images into a high-quality MP4 video file and return the path."""
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp_path = tmp.name
    
    # High-quality container resolution (512x512)
    vid_h, vid_w = 512, 512
    # Small image size to prevent pixel breakdown (256x256)
    img_h, img_w = 256, 256
    
    # Try H.264 (avc1) for maximum compatibility, fallback to mp4v
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    try:
        test_fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(tmp_path, test_fourcc, 2.0, (vid_w, vid_h))
        if out.isOpened():
            fourcc = test_fourcc
        out.release()
    except:
        pass

    out = cv2.VideoWriter(tmp_path, fourcc, 2.0, (vid_w, vid_h))
    
    # Calculate centering offsets
    y_off = (vid_h - img_h) // 2
    x_off = (vid_w - img_w) // 2
    
    for frame in frames:
        # Create a high-quality black background frame
        bg_frame = np.zeros((vid_h, vid_w, 3), dtype=np.uint8)
        
        # Resize the image to its "small" natural dimension for sharpness
        frame_small = frame.resize((img_w, img_h), Image.Resampling.LANCZOS)
        img_bgr = cv2.cvtColor(np.array(frame_small.convert("RGB")), cv2.COLOR_RGB2BGR)
        
        # Center the small image on the high-quality canvas
        bg_frame[y_off:y_off+img_h, x_off:x_off+img_w] = img_bgr
        
        # Write twice for 2fps (3 images -> 3 seconds)
        out.write(bg_frame)
        out.write(bg_frame)
    
    out.release()
    return tmp_path


# ─── Main Endpoint ────────────────────────────────────────────────────────────

import json

@app.post("/generate")
async def generate(
    prompt: Optional[str] = Form(default=None),
    image:  Optional[UploadFile] = File(default=None),
    source_lang: Optional[str] = Form(default="auto"),
    target_lang: Optional[str] = Form(default="target"),
):
    """Streaming Image-Text Translation Endpoint."""
    print(">>> [API] /generate hit - STREAMING JSON mode active <<<")
    
    if not image:
        raise HTTPException(status_code=400, detail="An image file is required.")
    
    targets = [t.strip() for t in target_lang.split(",") if t.strip()]
    count = len(targets)
    
    if count == 0:
        raise HTTPException(status_code=400, detail="At least one target language must be selected.")
    
    log.info(f">>> [API] target_lang: '{target_lang}' | targets: {targets} | count: {count}")
    
    instruction = prompt if prompt else "REFINE THE IMAGE"
    raw = await image.read()
    pil_img = bytes_to_pil(raw)

    async def event_generator():
        try:
            async def task_wrapper(idx, lang):
                result_img = await run_image_edit(pil_img, instruction.strip(), source_lang, lang, GEMINI_MODEL)
                buffered = io.BytesIO()
                result_img.save(buffered, format="JPEG", quality=75)
                return {
                    "language": lang, 
                    "image": base64.b64encode(buffered.getvalue()).decode(), 
                    "model": GEMINI_MODEL,
                    "index": idx,
                    "total": count
                }

            tasks = [task_wrapper(i, lang) for i, lang in enumerate(targets)]
            for future in asyncio.as_completed(tasks):
                result = await future
                yield json.dumps(result) + "\n"
        except Exception as e:
            log.error(f"Stream error: {e}", exc_info=True)
            yield json.dumps({"error": str(e)}) + "\n"

    return StreamingResponse(event_generator(), media_type="application/x-ndjson")


@app.post("/hairstyle")
async def hairstyle(
    image:  UploadFile = File(...),
    style_desc: str = Form(...),
    hair_color: Optional[str] = Form(default="keep original"),
    intensity: Optional[str] = Form(default="moderate change"),
    style_direction: Optional[str] = Form(default="textured"),
):
    """Hairstyle Transformation Endpoint with 3 variants."""
    log.info(">>> [API] /hairstyle hit <<<")
    
    raw = await image.read()
    pil_img = bytes_to_pil(raw)
    active_model = GEMINI_MODEL

    async def event_generator():
        try:
            async def task_wrapper(i):
                variant_label = f"Variant {i}"
                mod_desc = style_desc
                if i == 1: mod_desc += " (Focus: Layers, Texturizing, and natural Blending)"
                if i == 2: mod_desc += " (Focus: Modern Fade, Taper, and precise Line-up/Shape-up)"
                if i == 3: mod_desc += " (Focus: Distinct Fringe/Bangs, Volume elevation, and creative Parting)"
                
                result_img = await run_hairstyle_transform(pil_img, mod_desc, hair_color, intensity, style_direction, active_model)
                buffered = io.BytesIO()
                result_img.save(buffered, format="JPEG", quality=75)
                return {
                    "image": base64.b64encode(buffered.getvalue()).decode(),
                    "model": active_model,
                    "language": variant_label
                }

            tasks = [task_wrapper(i) for i in range(1, 4)]
            for future in asyncio.as_completed(tasks):
                result = await future
                yield json.dumps(result) + "\n"
        except Exception as e:
            log.error(f"Hairstyle stream error: {e}", exc_info=True)
            yield json.dumps({"error": str(e)}) + "\n"

    return StreamingResponse(event_generator(), media_type="application/x-ndjson")


@app.post("/beard")
async def beard(
    image:  UploadFile = File(...),
    beard_desc: str = Form(...),
    beard_color: Optional[str] = Form(default="keep original"),
    beard_style: Optional[str] = Form(default="neatly trimmed"),
):
    """Beard Transformation Endpoint with 3 variants."""
    log.info(">>> [API] /beard hit <<<")
    
    raw = await image.read()
    pil_img = bytes_to_pil(raw)
    active_model = GEMINI_MODEL

    async def event_generator():
        try:
            async def task_wrapper(i):
                variant_label = f"Variant {i}"
                mod_desc = beard_desc
                if i == 1: mod_desc += " (Sharp, masculine, luxury groomed finish)"
                if i == 2: mod_desc += " (Rugged, natural growth, high density)"
                if i == 3: mod_desc += " (Modern fade, realistic stubble, cinematic lighting)"
                
                result_img = await run_beard_transform(pil_img, mod_desc, beard_color, beard_style, active_model)
                buffered = io.BytesIO()
                result_img.save(buffered, format="JPEG", quality=75)
                return {
                    "image": base64.b64encode(buffered.getvalue()).decode(),
                    "model": active_model,
                    "language": variant_label
                }

            tasks = [task_wrapper(i) for i in range(1, 4)]
            for future in asyncio.as_completed(tasks):
                result = await future
                yield json.dumps(result) + "\n"
        except Exception as e:
            log.error(f"Beard stream error: {e}", exc_info=True)
            yield json.dumps({"error": str(e)}) + "\n"

    return StreamingResponse(event_generator(), media_type="application/x-ndjson")


@app.post("/multi-angle")
async def multi_angle(
    image_base64: str = Form(...),
    beard_desc: str = Form(default="groomed beard")
):
    """Generate 3-angle view video clip."""
    log.info(">>> [API] /multi-angle hit <<<")
    
    try:
        # Decode the base64 image
        header, encoded = image_base64.split(",", 1) if "," in image_base64 else ("", image_base64)
        raw_data = base64.b64decode(encoded)
        front_img = bytes_to_pil(raw_data)
        
        # Generate Right and Left angles in parallel
        right_task = run_angle_generation(front_img, "Right", beard_desc)
        left_task  = run_angle_generation(front_img, "Left",  beard_desc)
        right_img, left_img = await asyncio.gather(right_task, left_task)
        
        # Create Video: Front -> Right -> Left
        frames = [front_img, right_img, left_img]
        video_path = create_beard_video(frames)
        
        def iterfile():
            with open(video_path, mode="rb") as f:
                yield from f
            try:
                os.remove(video_path)
            except:
                pass
            
        return StreamingResponse(iterfile(), media_type="video/mp4")
        
    except Exception as e:
        log.error(f"Multi-angle error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ─── Health Check ─────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": str(DEVICE),
        "models_loaded": {k: v is not None for k, v in models.items()},
    }


# ─── Dev Entry Point ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8100)
