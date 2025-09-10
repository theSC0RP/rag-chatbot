# helpers.py

import hashlib
import re
from pathlib import Path

def ensure_dir(p):
  Path(p).mkdir(parents=True, exist_ok=True)

def file_bytes_hash(b):
  return hashlib.md5(b).hexdigest()

def save_uploaded_pdf_to_disk(upload, save_dir):
  ensure_dir(save_dir)
  data = upload.read()
  out_path = save_dir / f"{file_bytes_hash(data)}_{upload.name}"
  with open(out_path, "wb") as f:
    f.write(data)
  return out_path

def normalize_text(s):
  return re.sub(r"\s+", " ", s.lower()).strip()

def tokenize(s):
  return re.findall(r"[a-z0-9]{3,}", normalize_text(s))