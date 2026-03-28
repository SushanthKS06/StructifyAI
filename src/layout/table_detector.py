import cv2
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from ..config import settings
from ..utils.logger import logger


class TableDetector:
    def __init__(self):
        self.threshold = settings.table_detection_threshold
    
    def detect_tables(self, image: np.ndarray, ocr_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        logger.info("Detecting tables in document...")
        
        tables = []
        
        table_regions = self._find_table_regions(image)
        
        for region in table_regions:
            table_data = self._extract_table_data(region, ocr_results)
            if table_data:
                tables.append(table_data)
        
        logger.info(f"Detected {len(tables)} tables")
        return tables
    
    def _find_table_regions(self, image: np.ndarray) -> List[Dict[str, Any]]:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        horizontal = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
        vertical = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))
        
        temp1 = cv2.erode(binary, horizontal, iterations=2)
        horiz_lines = cv2.dilate(temp1, horizontal, iterations=3)
        
        temp2 = cv2.erode(binary, vertical, iterations=2)
        vert_lines = cv2.dilate(temp2, vertical, iterations=3)
        
        table_mask = cv2.add(horiz_lines, vert_lines)
        
        contours, _ = cv2.findContours(table_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        regions = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w > 100 and h > 50:
                regions.append({
                    "x": x,
                    "y": y,
                    "width": w,
                    "height": h,
                    "bbox": {"x_min": x, "y_min": y, "x_max": x+w, "y_max": y+h}
                })
        
        return regions
    
    def _extract_table_data(self, region: Dict[str, Any], ocr_results: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        rx = region["bbox"]["x_min"]
        ry = region["bbox"]["y_min"]
        rw = region["width"]
        rh = region["height"]
        
        cells = []
        for result in ocr_results:
            bbox = result.get("bbox", {})
            cx = bbox.get("x_min", 0)
            cy = bbox.get("y_min", 0)
            
            if rx <= cx <= rx + rw and ry <= cy <= ry + rh:
                cells.append({
                    "text": result.get("text", ""),
                    "bbox": bbox
                })
        
        if len(cells) < 4:
            return None
        
        rows = self._organize_into_rows(cells)
        
        return {
            "bbox": region["bbox"],
            "rows": rows,
            "row_count": len(rows),
            "col_count": max(len(row) for row in rows) if rows else 0
        }
    
    def _organize_into_rows(self, cells: List[Dict[str, Any]]) -> List[List[str]]:
        if not cells:
            return []
        
        sorted_cells = sorted(cells, key=lambda c: c["bbox"]["y_min"])
        
        rows = []
        current_row = []
        current_y = None
        y_threshold = 20
        
        for cell in sorted_cells:
            cell_y = cell["bbox"]["y_min"]
            
            if current_y is None:
                current_y = cell_y
                current_row.append(cell["text"])
            elif abs(cell_y - current_y) <= y_threshold:
                current_row.append(cell["text"])
            else:
                if current_row:
                    rows.append(current_row)
                current_row = [cell["text"]]
                current_y = cell_y
        
        if current_row:
            rows.append(current_row)
        
        return rows
    
    def detect_table_by_layout(self, ocr_results: List[Dict[str, Any]], image_shape: Tuple[int, int]) -> List[Dict[str, Any]]:
        tables = []
        
        sorted_by_y = sorted(ocr_results, key=lambda r: r.get("bbox", {}).get("y_min", 0))
        
        row_groups = []
        current_group = []
        current_y = None
        
        for result in sorted_by_y:
            bbox = result.get("bbox", {})
            y = bbox.get("y_min", 0)
            
            if current_y is None:
                current_y = y
                current_group.append(result)
            elif abs(y - current_y) <= 15:
                current_group.append(result)
            else:
                if len(current_group) >= 2:
                    row_groups.append(current_group)
                current_group = [result]
                current_y = y
        
        if len(current_group) >= 2:
            row_groups.append(current_group)
        
        if len(row_groups) >= 3:
            all_rows = []
            for group in row_groups:
                sorted_group = sorted(group, key=lambda r: r.get("bbox", {}).get("x_min", 0))
                all_rows.append([r.get("text", "") for r in sorted_group])
            
            tables.append({
                "rows": all_rows,
                "row_count": len(all_rows),
                "col_count": max(len(row) for row in all_rows) if all_rows else 0
            })
        
        return tables
