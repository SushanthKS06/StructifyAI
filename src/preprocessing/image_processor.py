import cv2
import numpy as np
from PIL import Image
from typing import Tuple, Optional
from ..config import settings
from ..utils.logger import logger


class ImagePreprocessor:
    def __init__(self):
        self.threshold_block_size = settings.threshold_block_size
        self.threshold_c = settings.threshold_c
        self.denoise_iterations = settings.denoise_iterations
    
    def preprocess(self, image: Image.Image) -> np.ndarray:
        img_array = np.array(image)
        
        if len(img_array.shape) == 3:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_array
        
        logger.info("Converting to grayscale complete")
        
        denoised = self._denoise(gray)
        logger.info("Denoising complete")
        
        binary = self._apply_threshold(denoised)
        logger.info("Thresholding complete")
        
        return binary
    
    def _denoise(self, image: np.ndarray) -> np.ndarray:
        for _ in range(self.denoise_iterations):
            image = cv2.fastNlMeansDenoising(image, None, 10, 7, 21)
        return image
    
    def _apply_threshold(self, image: np.ndarray) -> np.ndarray:
        if image.dtype != np.uint8:
            image = image.astype(np.uint8)
        
        binary = cv2.adaptiveThreshold(
            image,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            self.threshold_block_size,
            self.threshold_c
        )
        return binary
    
    def resize_for_ocr(self, image: np.ndarray, max_dimension: int = 2048) -> np.ndarray:
        h, w = image.shape[:2]
        if max(h, w) > max_dimension:
            scale = max_dimension / max(h, w)
            new_w = int(w * scale)
            new_h = int(h * scale)
            return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return image
    
    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        if image.dtype != np.uint8:
            image = image.astype(np.uint8)
        
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(image)
    
    def remove_borders(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY)
        
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            largest = max(contours, key=cv2.contourArea)
            x, y, cw, ch = cv2.boundingRect(largest)
            
            margin = 10
            x = max(0, x - margin)
            y = max(0, y - margin)
            cw = min(image.shape[1] - x, cw + 2 * margin)
            ch = min(image.shape[0] - y, ch + 2 * margin)
            
            return image[y:y+ch, x:x+cw]
        
        return image
