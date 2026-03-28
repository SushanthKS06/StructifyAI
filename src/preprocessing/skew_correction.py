import cv2
import numpy as np
from typing import Optional
from ..config import settings
from ..utils.logger import logger


class SkewCorrector:
    def __init__(self):
        self.angle_threshold = settings.skew_angle_threshold
    
    def detect_skew_angle(self, image: np.ndarray) -> float:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        coords = np.column_stack(np.where(binary > 0))
        
        if len(coords) == 0:
            return 0.0
        
        angle = cv2.minAreaRect(coords)[-1]
        
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
        
        return angle
    
    def correct_skew(self, image: np.ndarray, angle: Optional[float] = None) -> np.ndarray:
        if angle is None:
            angle = self.detect_skew_angle(image)
        
        if abs(angle) < self.angle_threshold:
            logger.info(f"Skew angle {angle:.2f} below threshold, skipping correction")
            return image
        
        logger.info(f"Correcting skew angle: {angle:.2f} degrees")
        
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        cos = np.abs(matrix[0, 0])
        sin = np.abs(matrix[0, 1])
        
        new_w = int((h * sin) + (w * cos))
        new_h = int((h * cos) + (w * sin))
        
        matrix[0, 2] += (new_w / 2) - center[0]
        matrix[1, 2] += (new_h / 2) - center[1]
        
        rotated = cv2.warpAffine(
            image, 
            matrix, 
            (new_w, new_h),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255)
        )
        
        return rotated
    
    def auto_correct(self, image: np.ndarray) -> np.ndarray:
        angle = self.detect_skew_angle(image)
        return self.correct_skew(image, angle)
