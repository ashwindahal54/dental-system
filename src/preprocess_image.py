
import os
import hashlib
import csv

from PIL import Image, ImageOps, ImageFile

# Allow Pillow to handle some truncated files cautiously.
# Fully corrupt images will still be skipped.
ImageFile.LOAD_TRUNCATED_IMAGES = False

# Project directory
BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

# Input and output directories
INPUT_PATH = os.path.join(
    BASE_DIR, "dataset", "organized_original"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR, "dataset", "processed"
)

RESULT_PATH = os.path.join(
    BASE_DIR, "results"
)

os.makedirs(OUTPUT_PATH, exist_ok=True)
os.makedirs(RESULT_PATH, exist_ok=True)

# Classification categories
CLASSES = [
    "Caries",
    "Healthy_Teeth",
    "Fractured_Teeth",
    "Impacted_Teeth",
    "Infection"
]

IMAGE_SIZE = (224, 224)

VALID_EXTENSIONS = (
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
)

summary = []
corrupt_images = []
duplicate_images = []

print("=" * 60)
print("DENTAL IMAGE PREPROCESSING")
print("=" * 60)

for class_name in CLASSES:

    input_folder = os.path.join(
        INPUT_PATH, class_name
    )

    output_folder = os.path.join(
        OUTPUT_PATH, class_name
    )

    os.makedirs(output_folder, exist_ok=True)

    print(f"\nProcessing: {class_name}")

    if not os.path.isdir(input_folder):
        print("Input folder not found!")
        continue

    valid_count = 0
    corrupt_count = 0
    duplicate_count = 0

    seen_hashes = set()

    files = sorted(os.listdir(input_folder))

    for filename in files:

        input_file = os.path.join(
            input_folder, filename
        )

        if not os.path.isfile(input_file):
            continue

        if not filename.lower().endswith(VALID_EXTENSIONS):
            continue

        try:
            # Check exact duplicate content within this class
            with open(input_file, "rb") as f:
                file_hash = hashlib.sha256(
                    f.read()
                ).hexdigest()

            if file_hash in seen_hashes:

                duplicate_count += 1

                duplicate_images.append({
                    "class": class_name,
                    "filename": filename,
                    "status": "Skipped - exact duplicate"
                })

                continue

            # Open and fully decode image
            with Image.open(input_file) as img:

                img.load()

                # Convert image to RGB
                img = img.convert("RGB")

                # Resize proportionally and pad to 224 x 224
                img = ImageOps.pad(
                    img,
                    IMAGE_SIZE,
                    method=Image.Resampling.LANCZOS,
                    color=(0, 0, 0),
                    centering=(0.5, 0.5)
                )

                # Generate safe output filename
                base_name = os.path.splitext(filename)[0]

                output_file = os.path.join(
                    output_folder,
                    base_name + ".jpg"
                )

                counter = 1

                while os.path.exists(output_file):

                    output_file = os.path.join(
                        output_folder,
                        f"{base_name}_{counter}.jpg"
                    )

                    counter += 1

                # Save processed image
                img.save(
                    output_file,
                    format="JPEG",
                    quality=95
                )

            seen_hashes.add(file_hash)
            valid_count += 1

        except Exception as e:

            corrupt_count += 1

            corrupt_images.append({
                "class": class_name,
                "filename": filename,
                "error": str(e)
            })

            print(f"Skipped corrupt image: {filename}")

    summary.append({
        "class": class_name,
        "processed_images": valid_count,
        "corrupt_images": corrupt_count,
        "duplicates_skipped": duplicate_count
    })

    print(f"Processed: {valid_count}")
    print(f"Corrupt: {corrupt_count}")
    print(f"Duplicates skipped: {duplicate_count}")

# Save preprocessing summary
summary_file = os.path.join(
    RESULT_PATH,
    "preprocessing_summary.csv"
)

with open(summary_file, "w", newline="", encoding="utf-8") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "class",
            "processed_images",
            "corrupt_images",
            "duplicates_skipped"
        ]
    )

    writer.writeheader()
    writer.writerows(summary)

# Save corrupt image details
with open(
    os.path.join(RESULT_PATH, "preprocessing_errors.csv"),
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=["class", "filename", "error"]
    )

    writer.writeheader()
    writer.writerows(corrupt_images)

# Save duplicate details
with open(
    os.path.join(RESULT_PATH, "preprocessing_duplicates.csv"),
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=["class", "filename", "status"]
    )

    writer.writeheader()
    writer.writerows(duplicate_images)

print("\n" + "=" * 60)
print("PREPROCESSING COMPLETED")
print("=" * 60)

print(
    "Total processed images:",
    sum(item["processed_images"] for item in summary)
)

print(
    "Total corrupt images:",
    sum(item["corrupt_images"] for item in summary)
)

print(
    "Total duplicates skipped:",
    sum(item["duplicates_skipped"] for item in summary)
)

print("\nProcessed images saved in:")
print(OUTPUT_PATH)
