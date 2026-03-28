# StructifyAI - Document Parsing System

Production-grade document parsing system that converts unstructured PDFs or scanned images into structured JSON with high accuracy and low latency.

## Features

- **Multi-format Support**: PDF, JPG, PNG, BMP, TIFF
- **Advanced Preprocessing**: Grayscale, thresholding, noise removal, skew correction
- **OCR Engine**: PaddleOCR with text and bounding box extraction
- **Layout Analysis**: Text blocks, headings, tables detection using OpenCV
- **Structured Extraction**: Key-value pairs, tables, sections
- **FastAPI Service**: REST API with `/parse-document` endpoint
- **Docker Support**: Containerized deployment

## Quick Start

### Local Development

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Run the server
python -m uvicorn src.main:app --reload
```

### Docker Deployment

```bash
# Build and run with Docker Compose
docker-compose up --build

# Or build manually
docker build -t structify-ai .
docker run -p 8000:8000 structify-ai
```

## API Usage

### POST /parse-document

```bash
curl -X POST -F "file=@document.pdf" http://localhost:8000/parse-document
```

### Response Format

```json
{
  "success": true,
  "request_id": "uuid",
  "processing_time": 2.345,
  "result": {
    "header": {},
    "fields": {
      "Name": "John Doe",
      "Email": "john@example.com"
    },
    "tables": [],
    "metadata": {
      "version": "1.0.0",
      "timestamp": "2024-01-01T00:00:00Z",
      "processor": "StructifyAI",
      "total_text_blocks": 10,
      "avg_confidence": 0.95
    }
  }
}
```

### Base64 Endpoint

```bash
curl -X POST -H "Content-Type: application/json" \
  -d '{"image_data":"base64_string"}' \
  http://localhost:8000/parse-document/base64
```

## Project Structure

```
StructifyAI/
├── src/
│   ├── main.py                 # FastAPI application
│   ├── config.py               # Configuration
│   ├── preprocessing/          # Image preprocessing
│   ├── ocr/                    # OCR extraction
│   ├── layout/                 # Layout analysis
│   ├── extraction/             # Structured extraction
│   └── utils/                  # Utilities
├── tests/                      # Test files
├── samples/                    # Sample documents
├── output/                     # Output JSON
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

## Configuration

Copy `.env.example` to `.env` and adjust settings:

- `OCR_USE_GPU`: Enable GPU acceleration
- `OCR_LANG`: OCR language (default: en)
- `THRESHOLD_BLOCK_SIZE`: Adaptive threshold block size
- `DENOISE_ITERATIONS`: Noise removal iterations

## Performance

- Typical latency: 1-3 seconds per page
- Supports multi-page PDFs
- Parallel processing ready

## License

MIT
