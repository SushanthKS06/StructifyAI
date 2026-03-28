import re
from typing import List, Dict, Any, Optional, Tuple
from ..config import settings
from ..utils.logger import logger


class KeyValueExtractor:
    def __init__(self):
        self.distance_threshold = settings.key_value_distance_threshold
        self.separators = [":", "-", "=", "→", "•", "●"]
    
    def extract(self, ocr_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        logger.info("Extracting key-value pairs...")
        
        key_values = self._extract_pairs(ocr_results)
        
        header = self._extract_header(ocr_results)
        
        logger.info(f"Extracted {len(key_values)} key-value pairs")
        
        return {
            "header": header,
            "fields": key_values
        }
    
    def _extract_pairs(self, ocr_results: List[Dict[str, Any]]) -> Dict[str, str]:
        key_values = {}
        
        for result in ocr_results:
            text = result.get("text", "")
            bbox = result.get("bbox", {})
            
            parsed = self._parse_key_value(text)
            if parsed:
                key, value = parsed
                key_values[key] = value
                continue
            
            matched = self._find_value_for_key(text, ocr_results, bbox)
            if matched:
                key_values[text] = matched
        
        return key_values
    
    def _parse_key_value(self, text: str) -> Optional[Tuple[str, str]]:
        for sep in self.separators:
            if sep in text:
                parts = text.split(sep, 1)
                if len(parts) == 2:
                    key = parts[0].strip()
                    value = parts[1].strip()
                    
                    if key and len(key) < 50 and len(value) < 200:
                        return (key, value)
        return None
    
    def _find_value_for_key(self, key_text: str, ocr_results: List[Dict[str, Any]], key_bbox: Dict[str, float]) -> Optional[str]:
        key_x = key_bbox.get("x_max", 0)
        key_y = key_bbox.get("y_min", 0)
        
        for result in ocr_results:
            if result.get("text", "") == key_text:
                continue
            
            bbox = result.get("bbox", {})
            x = bbox.get("x_min", 0)
            y = bbox.get("y_min", 0)
            
            if x > key_x and abs(y - key_y) < self.distance_threshold:
                return result.get("text", "")
        
        return None
    
    def _extract_header(self, ocr_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not ocr_results:
            return {}
        
        sorted_by_y = sorted(ocr_results, key=lambda r: r.get("bbox", {}).get("y_min", 0))
        
        header_candidates = []
        for result in sorted_by_y[:5]:
            text = result.get("text", "")
            bbox = result.get("bbox", {})
            y = bbox.get("y_min", 0)
            
            if len(text) > 3 and len(text) < 100:
                header_candidates.append({
                    "text": text,
                    "y": y,
                    "confidence": result.get("confidence", 0)
                })
        
        header = {}
        for candidate in header_candidates[:3]:
            header[candidate["text"]] = {"y_position": candidate["y"]}
        
        return header
    
    def extract_from_sections(self, sections: List[Dict[str, Any]]) -> Dict[str, Any]:
        all_fields = {}
        header = {}
        
        for section in sections:
            section_type = section.get("type", "body")
            blocks = section.get("blocks", [])
            
            for block in blocks:
                if block.get("type") == "key_value":
                    text = block.get("text", "")
                    parsed = self._parse_key_value(text)
                    if parsed:
                        key, value = parsed
                        all_fields[key] = value
                
                elif block.get("type") == "heading" and section_type == "heading":
                    header[section.get("name", "")] = block.get("text", "")
        
        return {
            "header": header,
            "fields": all_fields
        }
