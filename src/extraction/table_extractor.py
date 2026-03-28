from typing import List, Dict, Any
from ..utils.logger import logger


class TableExtractor:
    def extract(self, table_regions: List[Dict[str, Any]], ocr_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        logger.info("Extracting table data...")
        
        tables = []
        
        for region in table_regions:
            table = self._extract_table_from_region(region, ocr_results)
            if table and self._is_valid_table(table):
                tables.append(table)
        
        logger.info(f"Extracted {len(tables)} tables")
        return tables
    
    def _extract_table_from_region(self, region: Dict[str, Any], ocr_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        bbox = region.get("bbox", {})
        rx = bbox.get("x_min", 0)
        ry = bbox.get("y_min", 0)
        rw = bbox.get("x_max", 0) - rx
        rh = bbox.get("y_max", 0) - ry
        
        cells = []
        for result in ocr_results:
            cell_bbox = result.get("bbox", {})
            cx = cell_bbox.get("x_min", 0)
            cy = cell_bbox.get("y_min", 0)
            
            if rx <= cx <= rx + rw and ry <= cy <= ry + rh:
                cells.append({
                    "text": result.get("text", ""),
                    "row": int(cy / 20),
                    "col": int(cx / 50),
                    "bbox": cell_bbox
                })
        
        if not cells:
            return None
        
        rows_dict = {}
        for cell in cells:
            row_idx = cell["row"]
            col_idx = cell["col"]
            if row_idx not in rows_dict:
                rows_dict[row_idx] = {}
            rows_dict[row_idx][col_idx] = cell["text"]
        
        rows = []
        for row_idx in sorted(rows_dict.keys()):
            row_values = [rows_dict[row_idx].get(i, "") for i in range(max(rows_dict[row_idx].keys()) + 1)]
            rows.append(row_values)
        
        return {
            "rows": rows,
            "row_count": len(rows),
            "col_count": max(len(row) for row in rows) if rows else 0,
            "bbox": bbox
        }
    
    def _is_valid_table(self, table: Dict[str, Any]) -> bool:
        return (
            table.get("row_count", 0) >= 2 and 
            table.get("col_count", 0) >= 2
        )
    
    def extract_from_layout(self, layout_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        return layout_data.get("tables", [])
