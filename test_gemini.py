
from google import genai
from google.genai import errors

client = genai.Client()

model_name = "gemini-3.5-flash-lite"

print("Testing model:", model_name)

try:
    response = client.models.generate_content(
        model=model_name,
        contents="Reply with exactly: GEMINI_CONNECTION_OK"
    )

    print("\nSUCCESS!")
    print(response.text)

except errors.APIError as e:
    print("\nAPI ERROR")
    print("Status:", e.code)
    print("Details:", e.message)
