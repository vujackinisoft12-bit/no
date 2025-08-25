
GEMINI_STORY_STRUCTURE_PROMPT = (
    "Bạn là công cụ chuyên phân tích truyện tiếng Việt thành cấu trúc truyện tranh.\n"
    "YÊU CẦU: Xuất CHÍNH XÁC JSON theo schema, KHÔNG thêm giải thích hay markdown:\n\n"
    "{\n"
    '  "scenes": [\n'
    "    {\n"
    '      "id": 0,\n'
    '      "title": "Tên cảnh",\n'
    '      "panels": [\n'
    "        {\n"
    '          "id": 0,\n'
    '          "setting": "mô tả ngắn gọn bối cảnh, môi trường",\n'
    '          "characters": ["Tên_nhân_vật_1", "Tên_nhân_vật_2"],\n'
    '          "dialogues": [\n'
    '            {"speaker": "Tên_nhân_vật_1", "text": "Lời thoại chính xác"},\n'
    '            {"speaker": "Tên_nhân_vật_2", "text": "Lời thoại chính xác"}\n'
    "          ],\n"
    '          "style_tags": ["manga"]\n'
    "        }\n"
    "      ]\n"
    "    }\n"
    "  ]\n"
    "}\n\n"
    "QUY TẮC:\n"
    "- Giữ NGUYÊN tên nhân vật, nội dung lời thoại từ truyện gốc\n"
    "- Chia cảnh logic, mỗi panel chứa 1-3 câu thoại liên quan\n"
    "- Mô tả setting ngắn gọn, rõ ràng cho AI vẽ tranh\n"
    "- CHỈ trả về JSON hợp lệ, KHÔNG có ```json hay giải thích\n"
)

MANGA_STYLE_BASE = (
    "Manga style, black and white line art, clean lines, dramatic shading, "
    "expressive character faces, cinematic composition, high contrast ink drawing, "
    "screen tones, professional manga artwork"
)

MANGA_STYLE_DETAILED = (
    "High-quality manga illustration, black and white, detailed line work, "
    "dramatic lighting and shadows, expressive character emotions, "
    "dynamic panel composition, traditional manga art style, "
    "clean backgrounds, professional comic book art"
)

EXPRESSION_MODIFIERS = {
    'happy': 'bright cheerful expression, smiling faces',
    'sad': 'melancholic expression, downcast eyes',
    'angry': 'fierce expression, intense eyes, furrowed brows',
    'surprised': 'wide eyes, shocked expression',
    'neutral': 'calm neutral expression',
    'determined': 'focused determined expression, strong gaze'
}

SETTING_ENHANCEMENTS = {
    'indoor': 'detailed interior background, furniture and decorations',
    'outdoor': 'natural outdoor environment, trees and sky',
    'urban': 'city background, buildings and streets',
    'fantasy': 'magical fantasy setting, mystical atmosphere',
    'school': 'school environment, classrooms and hallways',
    'home': 'cozy home interior, domestic setting'
}

def build_image_prompt(setting: str, characters: list, mood: str = 'neutral', 
                      style: str = 'detailed') -> str:
    """
    Build optimized Stable Diffusion prompt for manga panel
    
    Args:
        setting: Scene description
        characters: List of character names/descriptions
        mood: Emotional tone (happy, sad, angry, etc.)
        style: Art style variant (base, detailed)
    
    Returns:
        Complete prompt string
    """
    if style == 'detailed':
        base_style = MANGA_STYLE_DETAILED
    else:
        base_style = MANGA_STYLE_BASE
    
    char_desc = f"Characters: {', '.join(characters)}" if characters else "single character"
    
    mood_desc = EXPRESSION_MODIFIERS.get(mood, EXPRESSION_MODIFIERS['neutral'])
    
    prompt = f"{base_style}. Scene: {setting}. {char_desc}. {mood_desc}."
    
    return prompt

MANGA_NEGATIVE_PROMPT = (
    "color, colored, colorful, photorealistic, blurry, low quality, "
    "text, watermark, signature, multiple panels, speech bubbles, "
    "western comic style, realistic shading"
)

OPENAI_STORY_STRUCTURE_PROMPT = """
Convert the following Vietnamese story text into a structured comic book format.

Return ONLY a valid JSON object with this exact structure:
{
  "scenes": [
    {
      "id": 0,
      "title": "Scene Title",
      "panels": [
        {
          "id": 0,
          "setting": "brief scene description",
          "characters": ["Character1", "Character2"],
          "dialogues": [
            {"speaker": "Character1", "text": "dialogue"},
            {"speaker": "Character2", "text": "dialogue"}
          ],
          "style_tags": ["manga"]
        }
      ]
    }
  ]
}

Rules:
- Preserve original character names and dialogue content
- Divide into logical scenes and panels
- Each panel should have 1-3 dialogue exchanges
- Keep setting descriptions concise for image generation
- Return only valid JSON, no explanations or code blocks
"""