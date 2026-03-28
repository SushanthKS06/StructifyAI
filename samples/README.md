# Sample Documents

Place your test documents here:
- PDF files (.pdf)
- Images (.jpg, .jpeg, .png, .bmp, .tiff)

## Test Commands

### Health Check
```bash
curl http://localhost:8000/health
```

### Parse Document
```bash
curl -X POST -F "file=@samples/your-document.png" http://localhost:8000/parse-document
```

### Parse PDF
```bash
curl -X POST -F "file=@samples/your-document.pdf" http://localhost:8000/parse-document
```

## Expected Output Format

```json
{
  "success": true,
  "request_id": "uuid",
  "processing_time": 2.345,
  "result": {
    "header": {},
    "fields": {
      "key": "value"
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
