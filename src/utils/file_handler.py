import os
from pathlib import Path
from typing import Union
import fitz
from PIL import Image
import io


def ensure_dir(path: str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def pdf_to_images(pdf_path: str, dpi: int = 300) -> list[Image.Image]:
    images = []
    doc = fitz.open(pdf_path)
    
    for page_num in range(len(doc)):
        page = doc[page_num]
        zoom = dpi / 72
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)
        
        img_data = pix.tobytes("png")
        img = Image.open(io.BytesIO(img_data))
        images.append(img)
    
    doc.close()
    return images


def load_image(image_path: str) -> Image.Image:
    return Image.open(image_path)


def save_image(image: Image.Image, output_path: str) -> None:
    image.save(output_path)


def get_file_extension(filename: str) -> str:
    return Path(filename).suffix.lower()


def is_pdf(filename: str) -> bool:
    return get_file_extension(filename) == '.pdf'


def is_image(filename: str) -> bool:
    ext = get_file_extension(filename)
    return ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']


def get_mime_type(filename: str) -> str:
    ext = get_file_extension(filename)
    mime_types = {
        '.pdf': 'application/pdf',
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.png': 'image/png',
        '.bmp': 'image/bmp',
        '.tiff': 'image/tiff',
        '.tif': 'image/tiff',
    }
    return mime_types.get(ext, 'application/octet-stream')
