
import os

from dotenv import load_dotenv
from google import genai


# Load environment variables from .env
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError(
        "GEMINI_API_KEY was not found in your .env file."
    )


# Gemini Live model
MODEL = "gemini-4-live"


# Initialize Gemini client
client = genai.Client(
    api_key=API_KEY,
    http_options={
        "api_version": "v1beta"
    }
)


def get_gemini_client():
    """
    Return the configured Gemini client.
    """
    return client


def get_live_config():
    """
    Return the Gemini Live configuration.
    """

    return {
        "response_modalities": ["AUDIO"],

        "input_audio_transcription": {},

        "output_audio_transcription": {},

        "system_instruction": (
            "You are AURA, a friendly and intelligent AI "
            "voice companion. Speak naturally, warmly and "
            "clearly. Keep your answers conversational and "
            "helpful. Avoid unnecessarily long responses."
        )
    }
