# StructifyAI - Document Parsing System

## Project Overview
Production-grade document parsing system that converts unstructured PDFs or scanned images into structured JSON with high accuracy and low latency.

## Project Structure
```
StructifyAI/
├── src/
│   ├── __init__.py
│   ├── main.py                 # FastAPI application
│   ├── config.py               # Configuration settings
│   ├── preprocessing/          # Image preprocessing
│   │   ├── __init__.py
│   │   ├── image_processor.py
│   │   └── skew_correction.py
│   ├── ocr/                    # OCR extraction
│   │   ├── __init__.py
│   │   └── paddle_ocr_engine.py
│   ├── layout/                 # Layout analysis
│   │   ├── __init__.py
│   │   ├── analyzer.py
│   │   └── table_detector.py
│   ├── extraction/             # Structured extraction
│   │   ├── __init__.py
│   │   ├── key_value_extractor.py
│   │   ├── table_extractor.py
│   │   └── json_generator.py
│   └── utils/                  # Utilities
│       ├── __init__.py
│       ├── file_handler.py
│       └── logger.py
├── tests/
│   ├── __init__.py
│   └── test_pipeline.py
├── samples/                    # Sample documents
├── output/                     # Output JSON files
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── README.md
└── .env.example
