import os
import io
import re
import json
import requests
import random
import time
import tempfile
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
from contextlib import contextmanager

from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify, send_file, send_from_directory
from flask_cors import CORS

from PIL import Image, ImageDraw, ImageFont, ImageOps
from PIL.ImageFont import FreeTypeFont
import cv2
import numpy as np

# Stable Diffusion (Stability)
from stability_sdk import client
import stability_sdk.interfaces.gooseai.generation.generation_pb2 as generation

# LLMs
import google.generativeai as genai

# Convert API
import convertapi

# Đọc .docx
try:
    from docx import Document
except ImportError:
    Document = None

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class HuggingFaceGenerator:
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api-inference.huggingface.co/models"
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {api_key}"})
        
    def generate(self, prompt: str, model: str = "stabilityai/stable-diffusion-xl-base-1.0") -> Optional[Image.Image]:
        """Generate image using HuggingFace API with retry logic"""
        url = f"{self.base_url}/{model}"
        
        data = {
            "inputs": prompt,
            "parameters": {
                "num_inference_steps": 20,
                "guidance_scale": 7.5,
                "width": 1024,
                "height": 1024
            }
        }
        
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = self.session.post(url, json=data, timeout=60)
                
                if response.status_code == 503:
                    wait_time = 20 * (attempt + 1)
                    logger.info(f"Model loading, waiting {wait_time} seconds...")
                    time.sleep(wait_time)
                    continue
                
                if response.status_code == 200:
                    image = Image.open(io.BytesIO(response.content))
                    logger.info("✓ Generated with HuggingFace")
                    return image
                else:
                    logger.error(f"HuggingFace error: {response.status_code} - {response.text}")
                    
            except requests.exceptions.Timeout:
                logger.error(f"HuggingFace timeout on attempt {attempt + 1}")
            except Exception as e:
                logger.error(f"HuggingFace generation failed on attempt {attempt + 1}: {e}")
                
            if attempt < max_retries - 1:
                time.sleep(5)  
        return None


class Config:
    """Centralized configuration with validation"""
    
    STABILITY_HOST = os.getenv('STABILITY_HOST', 'grpc.stability.ai:443')
    STABILITY_KEY = os.getenv('STABLE_DIFFUSION_API')
    OPENAI_API = os.getenv('OPEN_AI_API')
    CONVERT_API_KEY = os.getenv('CONVERT_API')
    GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
    HUGGINGFACE_API_KEY = os.getenv('HUGGINGFACE_API_KEY')
    
    IMAGES_DIR = './images'
    META_PATH = os.path.join(IMAGES_DIR, 'panel_meta.json')
    FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    DEFAULT_FONT_SIZE = 18
    DEFAULT_ENGINE = 'stable-diffusion-xl-1024-v1-0'
    
    MAX_RETRIES = 3
    RETRY_DELAY = 5
    REQUEST_TIMEOUT = 60
    
    @classmethod
    def validate(cls):
        """Validate required configuration"""
        required = ['GEMINI_API_KEY']
        missing = [key for key in required if not getattr(cls, key)]
        if missing:
            raise RuntimeError(f"Missing required config: {', '.join(missing)}")
            
        apis = [cls.STABILITY_KEY, cls.HUGGINGFACE_API_KEY]
        if not any(apis):
            raise RuntimeError("Need at least one API key: STABILITY_KEY or HUGGINGFACE_API_KEY")
            
        logger.info("✓ Configuration validated")

    @classmethod
    def get_available_generators(cls) -> List[str]:
        """Get list of available image generators"""
        generators = []
        if cls.STABILITY_KEY:
            generators.append('stability')
        if cls.HUGGINGFACE_API_KEY:
            generators.append('huggingface')
        return generators


os.environ['STABILITY_HOST'] = Config.STABILITY_HOST

# ====== APP SETUP ======
app = Flask(__name__)
CORS(app, resources={r'/*': {'origins': '*'}})

app.logger.setLevel(logging.INFO)

# ====== CONSTANTS ======
STYLE_MANGA = (
    "Manga style, black and white line art, clean lines, dramatic shading, expressive faces, "
    "cinematic composition, high-contrast ink, screen tones, professional manga artwork"
)

# ====== DATA MODELS ======
@dataclass
class Dialogue:
    speaker: str
    text: str
    
    def __post_init__(self):
        self.speaker = sanitize_text(self.speaker)
        self.text = sanitize_text(self.text)

@dataclass
class Panel:
    id: int
    setting: str
    characters: List[str]
    dialogues: List[Dialogue]
    style_tags: List[str] = field(default_factory=list)
    image_path: Optional[str] = None
    positions: Optional[List[Tuple[int, int]]] = None
    
    def __post_init__(self):
        self.setting = sanitize_text(self.setting)
        self.characters = [sanitize_text(char) for char in self.characters]

@dataclass
class Scene:
    id: int
    title: str
    panels: List[Panel]
    
    def __post_init__(self):
        self.title = sanitize_text(self.title)

@dataclass
class Comic:
    scenes: List[Scene]




# ====== UTILITIES ======
def ensure_dirs():
    """Create necessary directories"""
    os.makedirs(Config.IMAGES_DIR, exist_ok=True)


def sanitize_text(text: str) -> str:
    if not text:
        return ""

    text = re.sub(r'[^\w\s\u00C0-\u017F\u1EA0-\u1EF9.,!?;:()"\'`\-—–]', '', text)
    return text.strip()


def safe_path_join(base: str, path: str) -> str:
    full_path = os.path.join(base, path)
    if not full_path.startswith(os.path.abspath(base)):
        raise ValueError("Invalid path")
    return full_path


def validate_convert_params(data: Dict[str, Any]) -> Tuple[int, int, str, str]:
    try:
        cfg = int(data.get('cfg', 7))
        if not (1 <= cfg <= 20):
            raise ValueError("CFG scale must be between 1 and 20")
        
        steps = int(data.get('steps', 30))
        if not (10 <= steps <= 150):
            raise ValueError("Steps must be between 10 and 150")
        
        features = sanitize_text(data.get('features', ''))
        engine = data.get('engine', Config.DEFAULT_ENGINE)
        
        return cfg, steps, features, engine
        
    except (ValueError, TypeError) as e:
        raise ValueError(f"Invalid parameters: {e}")


@contextmanager
def temporary_file(suffix=''):
    fd, path = tempfile.mkstemp(suffix=suffix)
    try:
        os.close(fd)
        yield path
    finally:
        if os.path.exists(path):
            os.remove(path)


def read_text_from_upload_or_body(req) -> str:
    
    if 'file' in req.files:
        f = req.files['file']
        if not f.filename:
            raise ValueError('No file selected')
            
        ext = os.path.splitext(f.filename)[1].lower()
        
        if ext == '.txt':
            try:
                content = f.read().decode('utf-8')
                return sanitize_text(content)
            except UnicodeDecodeError:
                f.seek(0)
                try:
                    content = f.read().decode('utf-8-sig')  
                    return sanitize_text(content)
                except UnicodeDecodeError:
                    f.seek(0)
                    content = f.read().decode('latin1')  
                    return sanitize_text(content)
            
        elif ext == '.docx':
            if Document is None:
                raise RuntimeError('python-docx not installed. Run: pip install python-docx')
            
            with temporary_file(suffix='.docx') as tmp_path:
                with open(tmp_path, 'wb') as tmp_file:
                    tmp_file.write(f.read())
                
                doc = Document(tmp_path)
                content = '\n'.join([p.text for p in doc.paragraphs])
                return sanitize_text(content)
        else:
            raise ValueError('Supported file formats: .txt, .docx')
    
    data = req.get_json(silent=True) or {}
    text = data.get('text')
    if not text:
        raise ValueError('Missing text content. Send form-data file=.txt/.docx or JSON {"text": "..."}')
    
    return sanitize_text(text)


@app.route('/images/<path:filename>')
def serve_images(filename):
    try:        
        if not re.match(r'^[\w\-_\.]+$', filename):
            raise ValueError("Invalid filename")            
        return send_from_directory(Config.IMAGES_DIR, filename)
    except Exception as e:
        logger.error(f"Error serving image {filename}: {e}")
        return jsonify({'error': 'File not found'}), 404

# ====== LLM STRUCTURE ======
def llm_struct_story_vi(text: str) -> Comic:
    if not Config.GEMINI_API_KEY:
        raise RuntimeError('Missing GEMINI_API_KEY')
    
    genai.configure(api_key=Config.GEMINI_API_KEY)
    model = genai.GenerativeModel("models/gemini-1.5-flash")

    sys_prompt = (
        "Bạn là công cụ tiền xử lý truyện thành truyện tranh.\n"
        "YÊU CẦU XUẤT RA JSON THEO SCHEMA SAU, KHÔNG THÊM GIẢI THÍCH:\n"
        "{\n  \"scenes\": [\n    {\n      \"id\": 0,\n      \"title\": \"Tựa Cảnh\",\n      \"panels\": [\n        {\n          \"id\": 0,\n          \"setting\": \"mô tả ngắn bối cảnh\",\n          \"characters\": [\"Tên1\", \"Tên2\"],\n          \"dialogues\": [\n            {\"speaker\": \"Tên1\", \"text\": \"Lời thoại...\"},\n            {\"speaker\": \"Tên2\", \"text\": \"Lời thoại...\"}\n          ],\n          \"style_tags\": [\"manga\"]\n        }\n      ]\n    }\n  ]\n}\n"
        "Quy tắc:\n- Giữ nguyên nội dung chính, tên nhân vật theo truyện.\n"
        "- Chia cảnh hợp lý; mỗi panel chứa 1-3 lượt thoại.\n"
        "- Mỗi scene không quá 5 panels để tránh quá tải.\n"
        "- Setting phải mô tả cụ thể để AI có thể vẽ được.\n"
        "- Chỉ trả JSON hợp lệ. Không thêm markdown, không giải thích.\n"
    )

    user_prompt = f"Nội dung truyện:\n{text}"  
    try:
        resp = model.generate_content(sys_prompt + "\n\n" + user_prompt)
        raw = resp.text.strip()
    except Exception as e:
        raise RuntimeError(f'Error calling Gemini API: {e}')

    raw = re.sub(r'^```(json)?', '', raw, flags=re.MULTILINE).strip()
    raw = re.sub(r'```$', '', raw, flags=re.MULTILINE).strip()

    logger.info(f"Gemini response length: {len(raw)} characters")

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        logger.error(f"JSON decode error: {e}")
        logger.error(f"Raw response: {raw[:500]}...")
        raise RuntimeError(f'LLM returned invalid JSON: {e}')

    scenes: List[Scene] = []
    for scene_idx, s in enumerate(data.get('scenes', [])):
        panels: List[Panel] = []
        for panel_idx, p in enumerate(s.get('panels', [])):
            dialogues = []
            for dialogue_data in p.get('dialogues', []):
                try:
                    if isinstance(dialogue_data, dict):
                        speaker = dialogue_data.get('speaker', '')
                        text = dialogue_data.get('text', '')
                    else:
                        speaker = ''
                        text = str(dialogue_data)
                    
                    if text.strip(): 
                        dialogue = Dialogue(speaker=speaker, text=text)
                        dialogues.append(dialogue)
                        
                except Exception as e:
                    logger.warning(f"Skipping dialogue in scene {scene_idx}, panel {panel_idx}: {e}")
                    continue
            
            panel = Panel(
                id=p.get('id', panel_idx),
                setting=p.get('setting', 'Generic scene'),
                characters=p.get('characters', []),
                dialogues=dialogues,
                style_tags=p.get('style_tags', ['manga'])
            )
            panels.append(panel)
        
        if panels: 
            scene = Scene(
                id=s.get('id', scene_idx),
                title=s.get('title', f'Scene {scene_idx + 1}'),
                panels=panels
            )
            scenes.append(scene)
    
    if not scenes:
        raise ValueError("No valid scenes generated from input text")
    
    logger.info(f"Generated {len(scenes)} scenes with total {sum(len(s.panels) for s in scenes)} panels")
    return Comic(scenes=scenes)


# ====== IMAGE GENERATION ======
def get_stability_client(api_key: str, engine: str = None):
    if not api_key:
        raise RuntimeError('Missing STABILITY_KEY (Stability AI API key)')
    eng = engine or getattr(Config, "DEFAULT_ENGINE", None)
    if not eng:
        raise RuntimeError('Missing Stability engine id (DEFAULT_ENGINE)')
    return client.StabilityInference(key=api_key, verbose=True, engine=eng)

# ---- 2) Text measuring helpers ----
def text_width(s: str, font: ImageFont.FreeTypeFont) -> int:
    """Trả về bề rộng (px) của chuỗi (hỗ trợ \n)."""
    if not s:
        return 0
    try:
        # PIL >= 8 có getlength; fallback getbbox
        if hasattr(font, "getlength"):
            # tách dòng để lấy max width
            return max(int(font.getlength(line)) for line in s.split("\n")) or 0
        else:
            return max((font.getbbox(line)[2] - font.getbbox(line)[0]) for line in s.split("\n")) or 0
    except Exception:
        # fallback ước lượng theo cỡ chữ (gần đúng)
        avg = max(int(getattr(font, "size", 16) * 0.6), 8)
        return max(len(line) * avg for line in s.split("\n"))

def _line_height(font: ImageFont.FreeTypeFont) -> int:
    try:
        ascent, descent = font.getmetrics()
        return ascent + descent
    except Exception:
        return max(getattr(font, "size", 16) + 2, 18)

def _split_word_to_fit(word: str, font: ImageFont.FreeTypeFont, max_w: int) -> List[str]:
    """Chia 1 từ dài thành nhiều mảnh vừa max_w (không làm mất ký tự)."""
    parts = []
    i, n = 0, len(word)
    while i < n:
        lo, hi, best = 1, n - i, 1
        while lo <= hi:
            mid = (lo + hi) // 2
            seg = word[i:i+mid]
            if text_width(seg, font) <= max_w:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        parts.append(word[i:i+best])
        i += best
    return parts

def wrap_text(text: str, font: ImageFont.FreeTypeFont, max_width_px: int) -> List[str]:
    """Wrap theo pixel width, KHÔNG làm mất phần còn lại của từ dài."""
    if not text:
        return ['']
    words = text.split()
    if not words:
        return ['']

    lines: List[str] = []
    current = ''
    for word in words:
        candidate = (current + ' ' + word).strip() if current else word
        if text_width(candidate, font) <= max_width_px:
            current = candidate
            continue

        # Đẩy current xuống dòng nếu đang có nội dung
        if current:
            lines.append(current)
            current = ''

        # Tự thân từ còn quá dài → cắt an toàn theo pixel
        if text_width(word, font) > max_width_px:
            for chunk in _split_word_to_fit(word, font, max_width_px):
                if not current:
                    current = chunk
                else:
                    cand = (current + ' ' + chunk).strip()
                    if text_width(cand, font) <= max_width_px:
                        current = cand
                    else:
                        lines.append(current)
                        current = chunk
        else:
            # Từ vừa: bắt đầu dòng mới
            current = word

    if current:
        lines.append(current)
    return lines if lines else ['']

# ---- 3) Vẽ hội thoại lên ảnh ----
def add_dialogues_to_image(
    image: Image.Image,
    dialogues: List[Dialogue],
    positions: Optional[List[Tuple[int, int]]] = None
) -> Image.Image:
    """Vẽ hội thoại; tự tạo khung và tính chiều cao đúng với nhiều dòng."""
    img = image.copy()

    # Font
    try:
        font = ImageFont.truetype(Config.FONT_PATH, Config.DEFAULT_FONT_SIZE)
    except Exception:
        font = ImageFont.load_default()

    if not dialogues:
        return img

    lh = _line_height(font)

    # Trường hợp không có positions: thêm vùng trắng phía trên + viền đen
    if not positions:
        pad_top = max(120, len(dialogues) * (lh + 8) + 40)
        w, h = img.size
        result = Image.new('RGB', (w, h + pad_top), (255, 255, 255))
        result.paste(img, (0, pad_top))

        # Viền đen 5px bằng PIL (không cần OpenCV)
        result = ImageOps.expand(result, border=5, fill='black')

        draw = ImageDraw.Draw(result)
        x, y = 15, 10
        max_width = result.size[0] - 30

        for d in dialogues:
            speaker = (d.speaker or '').strip()
            text = (d.text or '').strip()
            full = f"{speaker}: {text}" if speaker else text
            lines = wrap_text(full, font, max_width)
            for line in lines:
                draw.text((x, y), line, fill='black', font=font)
                y += lh
            y += 8  # khoảng cách giữa các thoại

        return result

    # Có positions: vẽ khung theo nội dung đã wrap (đúng chiều cao)
    draw = ImageDraw.Draw(img)
    for idx, d in enumerate(dialogues):
        x, y = positions[idx] if positions and idx < len(positions) else (20, 20 + idx * (lh + 12))
        speaker = (d.speaker or '').strip()
        text = (d.text or '').strip()
        full = f"{speaker}: {text}" if speaker else text

        max_w = max(30, img.size[0] - x - 10)
        lines = wrap_text(full, font, max_w)
        text_w = max(text_width(line, font) for line in lines) if lines else 0
        text_h = len(lines) * lh

        box_w = min(text_w + 20, max_w)
        box_h = text_h + 10

        draw.rectangle([x-5, y-5, x + box_w, y + box_h], fill='white', outline='black')
        ty = y
        for line in lines:
            draw.text((x, ty), line, fill='black', font=font)
            ty += lh

    return img

def render_panel_image_with_fallback(panel, cfg: int = 7, steps: int = 30, name_prefix: str = 'panel') -> str:
    ensure_dirs()

    characters = panel.characters or []
    characters_str = ', '.join(characters) if characters else 'characters'
    prompt = f"{STYLE_MANGA} Scene: {panel.setting}. Characters: {characters_str}. Expressive faces matching the dialogue tone."

    img = None
    generation_method = None

    if Config.STABILITY_KEY:
        try:
            logger.info("Trying Stability AI...")
            stability_cli = get_stability_client(Config.STABILITY_KEY, getattr(Config, "DEFAULT_ENGINE", None))

            kwargs = dict(
                prompt=prompt,
                seed=random.randint(1, 2**32 - 1),
                steps=int(steps),
                cfg_scale=int(cfg),
                width=1024,
                height=1024,
                samples=1
            )
            sampler_enum = getattr(generation, "SAMPLER_K_DPMPP_2M", None)
            if sampler_enum is not None:
                kwargs["sampler"] = sampler_enum

            answer = stability_cli.generate(**kwargs)

            found = False
            for resp in answer:
                for artifact in getattr(resp, "artifacts", []):
                    if getattr(artifact, "finish_reason", None) == getattr(generation, "FILTER", object()):
                        raise RuntimeError('Content filtered by Stability AI')
                    if getattr(artifact, "type", None) == getattr(generation, "ARTIFACT_IMAGE", object()):
                        img = Image.open(io.BytesIO(artifact.binary)).convert('RGB')
                        generation_method = 'Stability AI'
                        found = True
                        break
                if found:
                    break

            if img:
                logger.info(" Generated with Stability AI")

        except Exception as e:
            logger.error(f" Stability AI failed: {e}")

    if img is None and getattr(Config, "HUGGINGFACE_API_KEY", None):
        try:
            logger.info("Trying HuggingFace...")
            hf_gen = HuggingFaceGenerator(Config.HUGGINGFACE_API_KEY)
            img = hf_gen.generate(prompt)
            if img:
                generation_method = 'HuggingFace'
                logger.info(" Generated with HuggingFace")
        except Exception as e:
            logger.error(f" HuggingFace failed: {e}")

    if img is None:
        logger.warning("Creating placeholder image - all generators failed")
        img = Image.new('RGB', (1024, 1024), (240, 240, 240))
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype(Config.FONT_PATH, 24)
        except Exception:
            font = ImageFont.load_default()

        text = f"Panel {getattr(panel, 'id', '?')}\n{getattr(panel, 'setting', '')}\nCharacters: {', '.join(characters)}"
        lines = text.split("\n")
        lh = _line_height(font)
        y = (img.height - lh * len(lines)) // 2
        for line in lines:
            w = text_width(line, font)
            x = (img.width - w) // 2
            draw.text((x, y), line, fill='black', font=font)
            y += lh

        generation_method = 'Placeholder'

    out_base = f"{name_prefix}_{getattr(panel, 'id', 'x')}"
    raw_path = os.path.join(Config.IMAGES_DIR, f"{out_base}_raw.png")
    img.save(raw_path)

    composed = add_dialogues_to_image(img, getattr(panel, 'dialogues', []))
    out_path = os.path.join(Config.IMAGES_DIR, f"{out_base}.png")
    composed.save(out_path)

    panel.image_path = out_path
    logger.info(f"Panel {getattr(panel, 'id', '?')} generated using {generation_method}")
    return out_path

# ====== METADATA MANAGEMENT ======
def load_meta() -> Dict[str, Any]:
    if os.path.exists(Config.META_PATH):
        try:
            with open(Config.META_PATH, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            logger.error(f"Error loading metadata: {e}")
    return {"panels": {}}


def save_meta(meta: Dict[str, Any]):
    ensure_dirs()
    
    if os.path.exists(Config.META_PATH):
        backup_path = Config.META_PATH + '.backup'
        try:
            import shutil
            shutil.copy2(Config.META_PATH, backup_path)
        except Exception as e:
            logger.warning(f"Could not create backup: {e}")
    
    try:
        with open(Config.META_PATH, 'w', encoding='utf-8') as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.error(f"Error saving metadata: {e}")
        raise


# ====== API ROUTES ======
@app.route('/', methods=['GET'])
def root():
    """Serve main page"""
    return render_template('index.html')


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    generators = Config.get_available_generators()
    return jsonify({
        'status': 'healthy',
        'available_generators': generators,
        'version': '1.0.0'
    })

@app.route('/convert', methods=['POST'])
def convert_route():
    """Convert text story to manga panels"""
    try:
        Config.validate()
        
        text = read_text_from_upload_or_body(request)
        if not text or len(text.strip()) < 10:
            raise ValueError('Text content too short (minimum 10 characters)')
        
        logger.info(f"Processing text of {len(text)} characters")
        
        if request.form:
            data = dict(request.form)
        else:
            data = request.get_json(silent=True) or {}
        
        cfg, steps, features, engine = validate_convert_params(data)
        logger.info(f"Parameters: cfg={cfg}, steps={steps}, engine={engine}")
        
        comic = llm_struct_story_vi(text)
        if not comic.scenes:
            raise ValueError('No scenes generated from input text')
        
        ensure_dirs()
        meta = load_meta()
        
        generated_panels = []
        failed_panels = []
        
        total_panels = sum(len(scene.panels) for scene in comic.scenes)
        logger.info(f"Generating {total_panels} panels...")
        
        for scene in comic.scenes:
            for panel in scene.panels:
                try:
                    if features:
                        panel.setting = f"{panel.setting}. {features}"
                    
                    out_path = render_panel_image_with_fallback(
                        panel, 
                        cfg=cfg, 
                        steps=steps, 
                        name_prefix=f's{scene.id}_p',
                    )

                    raw_path = out_path.replace('.png', '_raw.png')
                    if not os.path.exists(raw_path):
                        os.rename(out_path, raw_path)

                    base_img = Image.open(raw_path).convert("RGBA")
                    dialogues = [Dialogue(speaker=d.speaker, text=d.text) for d in panel.dialogues]
                    img_with_text = add_dialogues_to_image(base_img, dialogues, positions=panel.positions)                    
                    final_path = raw_path.replace('_raw.png', '.png')
                    img_with_text.save(final_path)

                    panel_key = f"{scene.id}_{panel.id}"
                    meta['panels'][panel_key] = {
                        'raw_path': raw_path,
                        'image_path': final_path,  
                        'dialogues': [{'speaker': d.speaker, 'text': d.text} for d in panel.dialogues],
                        'setting': panel.setting,
                        'characters': panel.characters,
                        'positions': panel.positions,
                        'scene_id': scene.id,
                        'panel_id': panel.id,
                        'created_at': time.time()
                    }
                    
                    generated_panels.append(final_path)
                    
                except Exception as e:
                    logger.error(f"Error generating panel {panel.id}: {e}")
                    failed_panels.append(panel.id)
                    continue
        
        save_meta(meta)
        
        if not generated_panels:
            raise RuntimeError('No panels were successfully generated')
        
        response = {
            'success': True,
            'data': {
                'scenes': [
                    {
                        'id': scene.id,
                        'title': scene.title,
                        'panels': [
                            {
                                'id': panel.id,
                                'image_path': meta['panels'][f"{scene.id}_{panel.id}"]['image_path'],
                                'setting': panel.setting,
                                'characters': panel.characters,
                                'dialogues': [
                                    {'speaker': d.speaker, 'text': d.text} 
                                    for d in panel.dialogues
                                ]
                            } for panel in scene.panels if f"{scene.id}_{panel.id}" in meta['panels']
                        ]
                    } for scene in comic.scenes
                ],
                'total_panels': len(generated_panels),
                'failed_panels': len(failed_panels),
                'generated_images': generated_panels
            }
        }
        
        if failed_panels:
            response['warnings'] = f"Failed to generate {len(failed_panels)} panels: {failed_panels}"
        
        logger.info(f"Successfully generated {len(generated_panels)}/{total_panels} panels")
        return jsonify(response)
        
    except ValueError as e:
        logger.error(f"Input validation error: {e}")
        return jsonify({'success': False, 'error': f'Input validation error: {str(e)}'}), 400
    except RuntimeError as e:
        logger.error(f"Service error: {e}")
        return jsonify({'success': False, 'error': f'Service error: {str(e)}'}), 503
    except Exception as e:
        logger.exception(f"Unexpected error in convert_route")
        return jsonify({'success': False, 'error': f'Unexpected error: {str(e)}'}), 500


@app.route('/editor', methods=['GET'])
def editor_page():
    return render_template('editor.html')



@app.route('/panels', methods=['GET'])
def list_panels():
    try:
        page = int(request.args.get('page', 1))
        per_page = int(request.args.get('per_page', 20))
        
        if page < 1 or per_page < 1 or per_page > 100:
            raise ValueError("Invalid pagination parameters")
        
        meta = load_meta()
        panels = meta.get('panels', {})
        
        sorted_panels = sorted(
            panels.items(), 
            key=lambda x: x[1].get('created_at', 0), 
            reverse=True
        )
        
        start_idx = (page - 1) * per_page
        end_idx = start_idx + per_page
        paginated_panels = dict(sorted_panels[start_idx:end_idx])
        
        return jsonify({
            'success': True,
            'data': {
                'panels': paginated_panels,
                'pagination': {
                    'page': page,
                    'per_page': per_page,
                    'total': len(panels),
                    'pages': (len(panels) + per_page - 1) // per_page
                }
            }
        })
    except ValueError as e:
        return jsonify({'success': False, 'error': str(e)}), 400
    except Exception as e:
        logger.error(f"Error listing panels: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/panel/<panel_id>', methods=['GET'])
def get_panel(panel_id: str):
    try:
        panel_id = sanitize_text(panel_id)
        meta = load_meta()
        
        if panel_id not in meta.get('panels', {}):
            return jsonify({'success': False, 'error': 'Panel not found'}), 404
        
        panel_info = meta['panels'][panel_id]
        return jsonify({
            'success': True,
            'data': {**panel_info}
        })

        
    except Exception as e:
        logger.error(f"Error getting panel {panel_id}: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/panel/<panel_id>', methods=['PUT'])
def update_panel(panel_id: str):
    try:
        panel_id = sanitize_text(panel_id)
        meta = load_meta()
        
        if panel_id not in meta.get('panels', {}):
            return jsonify({'success': False, 'error': 'Panel not found'}), 404
        
        data = request.get_json(force=True)
        panel_info = meta['panels'][panel_id]
        
        if 'dialogues' in data:
            if not isinstance(data['dialogues'], list):
                raise ValueError("Dialogues must be a list")
            
            if data['dialogues']:  
                dialogues = []
                for d in data['dialogues']:
                    if not isinstance(d, dict) or 'text' not in d:
                        continue
                    dialogues.append(Dialogue(
                        speaker=d.get('speaker', ''),
                        text=d.get('text', '')
                    ))
                panel_info['dialogues'] = [
                    {'speaker': d.speaker, 'text': d.text} for d in dialogues
                ]
            else:
                dialogues = [Dialogue(**d) for d in panel_info.get('dialogues', [])]
        else:
            dialogues = [Dialogue(**d) for d in panel_info.get('dialogues', [])]


        if 'positions' in data:
            if not isinstance(data['positions'], list):
                raise ValueError("Positions must be a list")
            panel_info['positions'] = data['positions']
        
        positions = panel_info.get('positions')
        
        img_path = panel_info['image_path']
        if not os.path.exists(img_path):
            raise RuntimeError("Original image not found")
            
        raw_path = img_path.replace('.png', '_raw.png')
        
        if os.path.exists(raw_path):
            base_img = Image.open(raw_path).convert('RGB')
        else:
            base_img = Image.open(img_path).convert('RGB')
        
        updated_img = add_dialogues_to_image(base_img, dialogues, positions=positions)
        updated_img.save(img_path)
        
        panel_info['updated_at'] = time.time()
        save_meta(meta)
        
        logger.info(f"Panel {panel_id} updated successfully")
        return jsonify({
            'success': True,
            'data': {
                'panel_id': panel_id,
                'image_path': img_path,
                'panel_info': panel_info
            }
        })
        
    except ValueError as e:
        return jsonify({'success': False, 'error': f'Invalid input: {str(e)}'}), 400
    except Exception as e:
        logger.error(f"Error updating panel {panel_id}: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500
    
@app.route('/panel/<panel_id>', methods=['DELETE'])
def delete_panel(panel_id: str):
    try:
        panel_id = sanitize_text(panel_id)
        meta = load_meta()
        
        if panel_id not in meta.get('panels', {}):
            return jsonify({'success': False, 'error': 'Panel not found'}), 404
        
        panel_info = meta['panels'][panel_id]
        
        for path_key in ['image_path']:
            if path_key in panel_info:
                img_path = panel_info[path_key]
                if os.path.exists(img_path):
                    os.remove(img_path)
                
                raw_path = img_path.replace('.png', '_raw.png')
                if os.path.exists(raw_path):
                    os.remove(raw_path)
        
        del meta['panels'][panel_id]
        save_meta(meta)
        
        logger.info(f"Panel {panel_id} deleted successfully")
        return jsonify({'success': True, 'message': f'Panel {panel_id} deleted'})
        
    except Exception as e:
        logger.error(f"Error deleting panel {panel_id}: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/export/pdf', methods=['POST'])
def export_pdf():
    try:
        if not Config.CONVERT_API_KEY:
            raise RuntimeError('PDF export requires CONVERT_API key')
        
        data = request.get_json(force=True) if request.is_json else {}
        panel_paths = data.get('panels', [])
        
        if not panel_paths:
            panel_paths = []
            if os.path.exists(Config.IMAGES_DIR):
                files = sorted([
                    os.path.join(Config.IMAGES_DIR, f) 
                    for f in os.listdir(Config.IMAGES_DIR)
                    if f.endswith('.png') and not f.endswith('_raw.png')
                ])
                panel_paths = files
        
        if not panel_paths:
            raise ValueError('No panels found for PDF export')
        
        valid_paths = []
        for path in panel_paths:
            if os.path.exists(path) and os.access(path, os.R_OK):
                valid_paths.append(path)
            else:
                logger.warning(f"Skipping invalid path: {path}")
        
        if not valid_paths:
            raise ValueError('No valid panel files found')
        
        logger.info(f"Exporting {len(valid_paths)} panels to PDF")
        
        convertapi.api_secret = Config.CONVERT_API_KEY
        
        try:
            result = convertapi.convert('pdf', {
                'Files': valid_paths,
                'ImageResolution': '150', 
                'MarginTop': '10',
                'MarginBottom': '10',
                'MarginLeft': '10',
                'MarginRight': '10'
            }, from_format='images')
            
            pdf_path = './manga_output.pdf'
            result.file.save(pdf_path)
            
            logger.info(f"PDF exported successfully to {pdf_path}")
            return send_file(
                pdf_path, 
                as_attachment=True, 
                download_name=f'manga_{int(time.time())}.pdf',
                mimetype='application/pdf'
            )
            
        except Exception as e:
            raise RuntimeError(f'PDF conversion failed: {e}')
        
    except ValueError as e:
        return jsonify({'success': False, 'error': f'Input error: {str(e)}'}), 400
    except RuntimeError as e:
        logger.error(f"PDF export error: {e}")
        return jsonify({'success': False, 'error': str(e)}), 503
    except Exception as e:
        logger.exception("Unexpected error in PDF export")
        return jsonify({'success': False, 'error': f'Export failed: {str(e)}'}), 500


@app.route('/export/zip', methods=['POST'])
def export_zip():
    """Export panels as ZIP file"""
    try:
        import zipfile
        
        data = request.get_json(force=True) if request.is_json else {}
        panel_paths = data.get('panels', [])
        
        if not panel_paths:
            meta = load_meta()
            panel_paths = [
                info['image_path'] for info in meta.get('panels', {}).values()
                if 'image_path' in info and os.path.exists(info['image_path'])
            ]
        
        if not panel_paths:
            raise ValueError('No panels found for ZIP export')
        
        zip_path = './manga_panels.zip'
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for i, panel_path in enumerate(panel_paths):
                if os.path.exists(panel_path):
                    filename = f'panel_{i+1:03d}.png'
                    zipf.write(panel_path, filename)
        
        logger.info(f"ZIP exported with {len(panel_paths)} panels")
        return send_file(
            zip_path,
            as_attachment=True,
            download_name=f'manga_panels_{int(time.time())}.zip',
            mimetype='application/zip'
        )
        
    except Exception as e:
        logger.error(f"ZIP export error: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500



# ====== ERROR HANDLERS ======
@app.errorhandler(404)
def not_found(error):
    return jsonify({'success': False, 'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'success': False, 'error': 'Internal server error'}), 500

# ====== MAIN ======
if __name__ == '__main__':
    try:
        Config.validate()
        ensure_dirs()
        app.run(
            host='0.0.0.0', 
            port=int(os.getenv('PORT', 5000)), 
            debug=os.getenv('DEBUG', 'False').lower() == 'true'
        )
    except Exception as e:
        print(f"Failed to start server: {e}")
        exit(1)


