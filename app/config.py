from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    model_id: str = "hf_hub:Marqo/nsfw-image-detection-384"
    local_files_only: bool = False
    max_file_size_mb: int = Field(default=25, ge=1)
    max_image_pixels: int = Field(default=25_000_000, ge=100_000)
    sample_positions: tuple[float, ...] = (0.1, 0.5, 0.9)
    ffmpeg_timeout_seconds: float = Field(default=15.0, gt=0.0)
    max_concurrent_inferences: int = Field(default=4, ge=1)
    torch_num_threads: int = Field(default=0, ge=0)
    nsfw_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    log_level: str = "INFO"

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024
