import os
import time
import uuid
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import numpy as np
from PIL import Image
import io

from .config import settings
from .utils.logger import logger
from .utils.file_handler import (
    ensure_dir, pdf_to_images, is_pdf, is_image, get_mime_type
)
from .preprocessing.image_processor import ImagePreprocessor
from .preprocessing.skew_correction import SkewCorrector
from .ocr.paddle_ocr_engine import PaddleOCREngine
from .layout.analyzer import LayoutAnalyzer
from .layout.table_detector import TableDetector
from .extraction.key_value_extractor import KeyValueExtractor
from .extraction.table_extractor import TableExtractor
from .extraction.json_generator import JSONGenerator


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Production-grade document parsing system"
)


class ParseResponse(BaseModel):
    success: bool
    request_id: str
    processing_time: float
    result: dict


@app.on_event("startup")
async def startup_event():
    ensure_dir(settings.upload_dir)
    ensure_dir(settings.output_dir)
    logger.info(f"{settings.app_name} v{settings.app_version} started")


@app.get("/")
async def root():
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "status": "running"
    }


@app.get("/health")
async def health_check():
    return {"status": "healthy"}


@app.post("/parse-document", response_model=ParseResponse)
async def parse_document(file: UploadFile = File(...)):
    start_time = time.time()
    request_id = str(uuid.uuid4())
    
    logger.info(f"Processing request {request_id}: {file.filename}")
    
    try:
        mime_type = get_mime_type(file.filename)
        if mime_type not in ['application/pdf', 'image/jpeg', 'image/png', 'image/bmp', 'image/tiff']:
            raise HTTPException(status_code=400, detail="Unsupported file type")
        
        content = await file.read()
        
        images = []
        if is_pdf(file.filename):
            pdf_path = os.path.join(settings.upload_dir, f"{request_id}.pdf")
            with open(pdf_path, 'wb') as f:
                f.write(content)
            images = pdf_to_images(pdf_path)
        elif is_image(file.filename):
            img = Image.open(io.BytesIO(content))
            images = [img]
        
        if not images:
            raise HTTPException(status_code=400, detail="Could not process image")
        
        all_results = []
        for page_num, image in enumerate(images):
            logger.info(f"Processing page {page_num + 1}/{len(images)}")
            
            preprocessor = ImagePreprocessor()
            processed = preprocessor.preprocess(image)
            
            skew_corrector = SkewCorrector()
            corrected = skew_corrector.auto_correct(processed)
            
            ocr_engine = PaddleOCREngine(use_gpu=settings.ocr_use_gpu)
            ocr_data = ocr_engine.extract_with_boxes(corrected)
            
            layout_analyzer = LayoutAnalyzer()
            image_shape = np.array(corrected).shape
            layout_data = layout_analyzer.analyze(ocr_data["text_blocks"], image_shape)
            
            table_detector = TableDetector()
            tables = table_detector.detect_table_by_layout(ocr_data["text_blocks"], image_shape)
            layout_data["tables"] = tables
            
            kv_extractor = KeyValueExtractor()
            extraction_data = kv_extractor.extract(ocr_data["text_blocks"])
            
            json_gen = JSONGenerator()
            result = json_gen.generate_from_ocr(ocr_data, layout_data, extraction_data)
            result["page_number"] = page_num + 1
            
            all_results.append(result)
        
        processing_time = time.time() - start_time
        
        final_result = {
            "pages": all_results,
            "total_pages": len(all_results)
        }
        
        if len(all_results) == 1:
            final_result = all_results[0]
        
        return ParseResponse(
            success=True,
            request_id=request_id,
            processing_time=round(processing_time, 3),
            result=final_result
        )
        
    except Exception as e:
        logger.error(f"Error processing request {request_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/parse-document/base64")
async def parse_document_base64(data: dict):
    start_time = time.time()
    request_id = str(uuid.uuid4())
    
    logger.info(f"Processing base64 request {request_id}")
    
    try:
        import base64
        
        image_data = data.get("image_data", "")
        if not image_data:
            raise HTTPException(status_code=400, detail="Missing image_data")
        
        if "," in image_data:
            image_data = image_data.split(",")[1]
        
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes))
        
        preprocessor = ImagePreprocessor()
        processed = preprocessor.preprocess(image)
        
        skew_corrector = SkewCorrector()
        corrected = skew_corrector.auto_correct(processed)
        
        ocr_engine = PaddleOCREngine(use_gpu=settings.ocr_use_gpu)
        ocr_data = ocr_engine.extract_with_boxes(corrected)
        
        layout_analyzer = LayoutAnalyzer()
        image_shape = np.array(corrected).shape
        layout_data = layout_analyzer.analyze(ocr_data["text_blocks"], image_shape)
        
        table_detector = TableDetector()
        tables = table_detector.detect_table_by_layout(ocr_data["text_blocks"], image_shape)
        layout_data["tables"] = tables
        
        kv_extractor = KeyValueExtractor()
        extraction_data = kv_extractor.extract(ocr_data["text_blocks"])
        
        json_gen = JSONGenerator()
        result = json_gen.generate_from_ocr(ocr_data, layout_data, extraction_data)
        
        processing_time = time.time() - start_time
        
        return ParseResponse(
            success=True,
            request_id=request_id,
            processing_time=round(processing_time, 3),
            result=result
        )
        
    except Exception as e:
        logger.error(f"Error processing base64 request {request_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=settings.host, port=settings.port)
