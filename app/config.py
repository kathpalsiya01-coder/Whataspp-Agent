from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    whatsapp_verify_token: str
    whatsapp_access_token: str
    whatsapp_phone_number_id: str
    groq_api_key: str

    whatsapp_api_version: str = "v21.0"
    groq_chat_model: str = "openai/gpt-oss-120b"
    groq_vision_model: str = "qwen/qwen3.8-27b"
    groq_whisper_model: str = "whisper-large-v3-turbo"
    chroma_persist_dir: str = "chroma_db"
    feedback_log_path: str = "feedback.jsonl"

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )


settings = Settings()
