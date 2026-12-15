"""
Gemini API Interface

Connects project to Gemini: sends prompts, requests structured JSON repsonses, 
handles temporary API errors with retries, and records token usage
"""

import time
from google import genai
from google.genai import types

MODEL = "gemini-3.5-flash-lite"
client = genai.Client()  # reads GEMINI_API_KEY

def ask(system, prompt, schema, retries=3):
    """Return (parsed object, usage dict). schema is a Pydantic model."""
    for attempt in range(retries):
        try:
            r = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    thinking_config=types.ThinkingConfig(thinking_level="high"),
                    response_mime_type="application/json",
                    response_json_schema=schema.model_json_schema(),
                ),
            )
            u = r.usage_metadata
            usage = {"model": MODEL,
                     "input": u.prompt_token_count,
                     "output": (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)}
            return schema.model_validate_json(r.text), usage
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(5 * (2 ** attempt))