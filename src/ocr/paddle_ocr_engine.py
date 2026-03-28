import numpy as np
from PIL import Image
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from paddleocr import PaddleOCR
from ..config import settings
from ..utils.logger import logger


@dataclass
class OCRResult:
    text: str
    bbox: List[List[float]]
    confidence: float
    angle: Optional[float] = None


class PaddleOCREngine:
    def __init__(self, use_gpu: bool = False):
        self.use_gpu = use_gpu
        self.ocr = None
        self._initialize()
    
    def _initialize(self):
        logger.info("Initializing PaddleOCR...")
        self.ocr = PaddleOCR(
            use_angle_cls=settings.ocr_use_angle_cls,
            lang=settings.ocr_lang,
            use_gpu=self.use_gpu,
            show_log=settings.ocr_show_log,
            det_db_thresh=0.3,
            det_db_box_thresh=0.5,
            rec_batch_num=6
        )
        logger.info("PaddleOCR initialized successfully")
    
    def extract(self, image: Image.Image | np.ndarray) -> List[OCRResult]:
        if isinstance(image, Image.Image):
            img_array = np.array(image)
        else:
            img_array = image
        
        if len(img_array.shape) == 2:
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_GRAY2BGR)
        else:
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        
        logger.info("Running OCR extraction...")
        result = self.ocr.ocr(img_bgr, cls=True)
        
        if not result or not result[0]:
            logger.warning("No text detected in image")
            return []
        
        ocr_results = []
        for line in result[0]:
            bbox = line[0]
            text = line[1][0]
            confidence = line[1][1]
            
            ocr_results.append(OCRResult(
                text=text,
                bbox=bbox,
                confidence=confidence
            ))
        
        logger.info(f"Extracted {len(ocr_results)} text elements")
        return ocr_results
    
    def extract_with_boxes(self, image: Image.Image | np.ndarray) -> Dict[str, Any]:
        if isinstance(image, Image.Image):
            img_array = np.array(image)
        else:
            img_array = image
        
        if len(img_array.shape) == 2:
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_GRAY2BGR)
        else:
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        
        result = self.ocr.ocr(img_bgr, cls=True)
        
        if not result or not result[0]:
            return {"text_blocks": [], "full_text": ""}
        
        text_blocks = []
        full_text_parts = []
        
        for line in result[0]:
            bbox = line[0]
            text = line[1][0]
            confidence = line[1][1]
            
            x_coords = [point[0] for point in bbox]
            y_coords = [point[1] for point in bbox]
            
            block = {
                "text": text,
                "bbox": {
                    "x_min": min(x_coords),
                    "y_min": min(y_coords),
                    "x_max": max(x_coords),
                    "y_max": max(y_coords),
                    "width": max(x_coords) - min(x_coords),
                    "height": max(y_coords) - min(y_coords)
                },
                "confidence": confidence,
                "center": {
                    "x": sum(x_coords) / 4,
                    "y": sum(y_coords) / 4
                }
            }
            text_blocks.append(block)
            full_text_parts.append(text)
        
        return {
            "text_blocks": text_blocks,
            "full_text": "\n".join(full_text_parts)
        }


import cv2
