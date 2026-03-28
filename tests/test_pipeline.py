import pytest
import json
from pathlib import Path
from PIL import Image
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing.image_processor import ImagePreprocessor
from src.preprocessing.skew_correction import SkewCorrector
from src.layout.analyzer import LayoutAnalyzer
from src.extraction.key_value_extractor import KeyValueExtractor
from src.extraction.json_generator import JSONGenerator


class TestImagePreprocessor:
    def test_preprocess_returns_numpy_array(self):
        img = Image.new('RGB', (100, 100), color='white')
        processor = ImagePreprocessor()
        result = processor.preprocess(img)
        assert isinstance(result, np.ndarray)
    
    def test_grayscale_conversion(self):
        img = Image.new('RGB', (100, 100), color='red')
        processor = ImagePreprocessor()
        result = processor.preprocess(img)
        assert len(result.shape) == 2
    
    def test_resize_for_ocr(self):
        img = np.ones((3000, 2000), dtype=np.uint8) * 255
        processor = ImagePreprocessor()
        result = processor.resize_for_ocr(img, max_dimension=2048)
        assert max(result.shape) <= 2048


class TestSkewCorrector:
    def test_detect_skew_angle(self):
        img = np.ones((500, 500), dtype=np.uint8) * 255
        corrector = SkewCorrector()
        angle = corrector.detect_skew_angle(img)
        assert -90 <= angle <= 90
    
    def test_correct_skew(self):
        img = np.ones((500, 500), dtype=np.uint8) * 255
        corrector = SkewCorrector()
        result = corrector.correct_skew(img, angle=5.0)
        assert result is not None


class TestLayoutAnalyzer:
    def test_analyze_empty_results(self):
        analyzer = LayoutAnalyzer()
        result = analyzer.analyze([], (100, 100))
        assert "text_blocks" in result
        assert "sections" in result
    
    def test_classify_block_types(self):
        analyzer = LayoutAnalyzer()
        blocks = [
            {
                "text": "Header Text",
                "bbox": {"x_min": 0, "y_min": 0, "x_max": 100, "y_max": 50, "width": 100, "height": 50},
                "confidence": 0.9
            },
            {
                "text": "Name: John",
                "bbox": {"x_min": 0, "y_min": 60, "x_max": 80, "y_max": 80, "width": 80, "height": 20},
                "confidence": 0.9
            }
        ]
        result = analyzer.analyze(blocks, (500, 500))
        assert result["statistics"]["total_blocks"] == 2


class TestKeyValueExtractor:
    def test_extract_key_value_pairs(self):
        extractor = KeyValueExtractor()
        ocr_results = [
            {"text": "Name: John Doe", "bbox": {"x_min": 0, "y_min": 0, "x_max": 100, "y_max": 20}},
            {"text": "Email: john@example.com", "bbox": {"x_min": 0, "y_min": 30, "x_max": 150, "y_max": 50}}
        ]
        result = extractor.extract(ocr_results)
        assert "fields" in result
    
    def test_parse_key_value(self):
        extractor = KeyValueExtractor()
        result = extractor._parse_key_value("Name: John Doe")
        assert result == ("Name", "John Doe")


class TestJSONGenerator:
    def test_generate_output(self):
        generator = JSONGenerator()
        output = generator.generate(
            header={"title": "Test"},
            fields={"name": "John"},
            tables=[]
        )
        assert "header" in output
        assert "fields" in output
        assert "metadata" in output
    
    def test_calculate_avg_confidence(self):
        generator = JSONGenerator()
        ocr_data = {
            "text_blocks": [
                {"confidence": 0.9},
                {"confidence": 0.8},
                {"confidence": 0.7}
            ]
        }
        avg = generator._calculate_avg_confidence(ocr_data)
        assert avg == 0.8


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
