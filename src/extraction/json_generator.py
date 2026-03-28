import json
from typing import Dict, Any, List, Optional
from datetime import datetime
from ..utils.logger import logger


class JSONGenerator:
    def __init__(self):
        self.version = "1.0.0"
    
    def generate(
        self,
        header: Dict[str, Any],
        fields: Dict[str, Any],
        tables: List[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        logger.info("Generating structured JSON output...")
        
        output = {
            "header": header,
            "fields": fields,
            "tables": tables,
            "metadata": self._create_metadata(metadata)
        }
        
        logger.info("JSON generation complete")
        return output
    
    def _create_metadata(self, metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        base_metadata = {
            "version": self.version,
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "processor": "StructifyAI"
        }
        
        if metadata:
            base_metadata.update(metadata)
        
        return base_metadata
    
    def generate_from_ocr(
        self,
        ocr_data: Dict[str, Any],
        layout_data: Dict[str, Any],
        extraction_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        header = extraction_data.get("header", {})
        fields = extraction_data.get("fields", {})
        tables = layout_data.get("tables", [])
        
        metadata = {
            "total_text_blocks": len(ocr_data.get("text_blocks", [])),
            "total_sections": len(layout_data.get("sections", [])),
            "total_tables": len(tables),
            "avg_confidence": self._calculate_avg_confidence(ocr_data)
        }
        
        return self.generate(header, fields, tables, metadata)
    
    def _calculate_avg_confidence(self, ocr_data: Dict[str, Any]) -> float:
        blocks = ocr_data.get("text_blocks", [])
        if not blocks:
            return 0.0
        
        confidences = [b.get("confidence", 0) for b in blocks]
        return round(sum(confidences) / len(confidences), 3)
    
    def save_to_file(self, data: Dict[str, Any], output_path: str) -> None:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved JSON output to {output_path}")
    
    def to_json_string(self, data: Dict[str, Any]) -> str:
        return json.dumps(data, indent=2, ensure_ascii=False)
