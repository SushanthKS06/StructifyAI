import cv2
import numpy as np
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
from ..config import settings
from ..utils.logger import logger


@dataclass
class TextBlock:
    text: str
    bbox: Dict[str, float]
    confidence: float
    block_type: str = "text"
    section: str = "body"


class LayoutAnalyzer:
    def __init__(self):
        self.min_height = settings.min_text_block_height
        self.min_width = settings.min_text_block_width
        self.heading_ratio = settings.heading_height_ratio
    
    def analyze(self, ocr_results: List[Dict[str, Any]], image_shape: Tuple[int, int]) -> Dict[str, Any]:
        logger.info("Analyzing document layout...")
        
        text_blocks = self._create_text_blocks(ocr_results)
        
        self._classify_block_types(text_blocks)
        
        sections = self._identify_sections(text_blocks, image_shape)
        
        logger.info(f"Layout analysis complete: {len(text_blocks)} blocks, {len(sections)} sections")
        
        return {
            "text_blocks": text_blocks,
            "sections": sections,
            "statistics": self._get_statistics(text_blocks, sections)
        }
    
    def _create_text_blocks(self, ocr_results: List[Dict[str, Any]]) -> List[TextBlock]:
        blocks = []
        for result in ocr_results:
            block = TextBlock(
                text=result.get("text", ""),
                bbox=result.get("bbox", {}),
                confidence=result.get("confidence", 0.0)
            )
            blocks.append(block)
        return blocks
    
    def _classify_block_types(self, blocks: List[TextBlock]) -> None:
        if not blocks:
            return
        
        heights = [b.bbox.get("height", 0) for b in blocks]
        avg_height = np.mean(heights) if heights else 0
        
        for block in blocks:
            height = block.bbox.get("height", 0)
            
            if height > avg_height * self.heading_ratio:
                block.block_type = "heading"
            elif self._is_key_value_pattern(block.text):
                block.block_type = "key_value"
            else:
                block.block_type = "text"
    
    def _is_key_value_pattern(self, text: str) -> bool:
        separators = [":", "-", "=", "→"]
        for sep in separators:
            if sep in text and len(text.split(sep)[0].strip()) < 30:
                return True
        return False
    
    def _identify_sections(self, blocks: List[TextBlock], image_shape: Tuple[int, int]) -> List[Dict[str, Any]]:
        if not blocks:
            return []
        
        img_height = image_shape[0]
        sorted_by_y = sorted(blocks, key=lambda b: b.bbox.get("y_min", 0))
        
        sections = []
        current_section = {
            "name": "Section 1",
            "type": "body",
            "blocks": []
        }
        
        for block in sorted_by_y:
            y_pos = block.bbox.get("y_min", 0)
            relative_y = y_pos / img_height
            
            if block.block_type == "heading" and relative_y < 0.3:
                if current_section["blocks"]:
                    sections.append(current_section)
                    current_section = {
                        "name": block.text[:30] if len(block.text) > 30 else block.text,
                        "type": "heading",
                        "blocks": []
                    }
                else:
                    current_section["name"] = block.text[:30]
                    current_section["type"] = "heading"
            
            current_section["blocks"].append({
                "text": block.text,
                "type": block.block_type,
                "bbox": block.bbox
            })
        
        if current_section["blocks"]:
            sections.append(current_section)
        
        return sections
    
    def _get_statistics(self, blocks: List[TextBlock], sections: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "total_blocks": len(blocks),
            "headings": sum(1 for b in blocks if b.block_type == "heading"),
            "key_values": sum(1 for b in blocks if b.block_type == "key_value"),
            "text_blocks": sum(1 for b in blocks if b.block_type == "text"),
            "sections": len(sections)
        }
    
    def detect_columns(self, blocks: List[TextBlock], image_width: int) -> int:
        if not blocks:
            return 1
        
        x_positions = [b.bbox.get("x_min", 0) for b in blocks]
        
        x_sorted = sorted(set(x_positions))
        gaps = []
        for i in range(1, len(x_sorted)):
            gap = x_sorted[i] - x_sorted[i-1]
            gaps.append(gap)
        
        if not gaps:
            return 1
        
        median_gap = np.median(gaps)
        threshold = median_gap * 2
        
        column_groups = [x_sorted[0]]
        for x in x_sorted[1:]:
            if x - column_groups[-1] > threshold:
                column_groups.append(x)
        
        return len(column_groups)
