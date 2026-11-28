import os
from pathlib import Path
from config.dataset import (
    DATASET_PATH,
    SUPPORTED_EXTENSION,
    PETA_SLUG_AKTOR_TARGET_RESMI,
    normalisasi_slug_identitas_aktor,
)

def scan_images(actor_folder_path):
    """Scan and return list of supported image file paths inside an actor folder."""
    folder = Path(actor_folder_path)
    if not folder.exists() or not folder.is_dir():
        return []
    
    image_files = []
    for ext in SUPPORTED_EXTENSION:
        image_files.extend(list(folder.glob(f"*.{ext}")))
        image_files.extend(list(folder.glob(f"*.{ext.upper()}")))
    
    return sorted(list(set(image_files)))

def scan_actor(actor_folder_path):
    """Scan single actor folder and return actor summary dict if in 7-actor allowlist."""
    folder = Path(actor_folder_path)
    slug_bersih = normalisasi_slug_identitas_aktor(folder.name)
    actor_name = PETA_SLUG_AKTOR_TARGET_RESMI.get(slug_bersih)
    if actor_name is None:
        return None
    images = scan_images(folder)
    
    return {
        "actor": actor_name,
        "folder_name": folder.name,
        "images": len(images),
        "folder": str(folder.relative_to(DATASET_PATH.parent.parent)),
        "image_paths": [str(p) for p in images]
    }

def scan_dataset(dataset_path=DATASET_PATH):
    """Scan full actors dataset directory and return summary list for active 7 target actors."""
    base = Path(dataset_path)
    if not base.exists():
        return []
    
    actors_summary = []
    for entry in sorted(base.iterdir()):
        if entry.is_dir():
            summary = scan_actor(entry)
            if summary is not None:
                actors_summary.append(summary)
            
    return actors_summary
