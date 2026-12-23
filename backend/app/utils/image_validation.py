import io
from pathlib import Path

import cv2
import numpy as np
from fastapi import HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from app.core.config import settings

ALLOWED_EXTENSIONS = {".jpg", ".jpeg"}
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/pjpeg", "application/octet-stream"}


def validate_and_read_image(file: UploadFile) -> tuple[bytes, Path]:
    filename = Path(file.filename or "")
    extension = filename.suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Only JPG/JPEG images are supported")

    if file.content_type and file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=400, detail="Invalid image content type")

    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    content = file.file.read(max_bytes + 1)
    if not content:
        raise HTTPException(status_code=400, detail="Empty image file")
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413, detail=f"Image exceeds maximum size of {settings.max_upload_size_mb} MB"
        )

    try:
        with Image.open(io.BytesIO(content)) as image:
            if image.format != "JPEG":
                raise HTTPException(status_code=400, detail="Image must be a valid JPEG file")
            width, height = image.size
            image.verify()
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image") from exc

    if width < 32 or height < 32 or max(width, height) > settings.max_image_dimension:
        raise HTTPException(status_code=400, detail="Image dimensions are outside the supported range")

    decoded = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise HTTPException(status_code=400, detail="Unable to decode uploaded JPEG image")

    return content, Path(filename.name)
