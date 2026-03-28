import os
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    app_name: str = "StructifyAI"
    app_version: str = "1.0.0"
    
    # OCR Settings
    ocr_lang: str = "en"
    ocr_use_angle_cls: bool = True
    ocr_use_gpu: bool = False
    ocr_show_log: bool = False
    
    # Preprocessing Settings
    threshold_block_size: int = 11
    threshold_c: int = 2
    denoise_iterations: int = 3
    skew_angle_threshold: float = 0.5
    
    # Layout Analysis Settings
    min_text_block_height: int = 10
    min_text_block_width: int = 20
    heading_height_ratio: float = 1.5
    table_detection_threshold: float = 0.7
    
    # Extraction Settings
    key_value_distance_threshold: int = 50
    section_merge_threshold: int = 30
    
    # Performance Settings
    max_workers: int = 4
    cache_enabled: bool = True
    cache_ttl: int = 3600
    
    # Paths
    upload_dir: str = "uploads"
    output_dir: str = "output"
    sample_dir: str = "samples"
    
    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = False
    
    class Config:
        env_file = ".env"
        case_sensitive = False


settings = Settings()
