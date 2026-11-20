#!/usr/bin/env python3
"""
scripts/pack_data.py

Packs the extracted face crops (data/ffpp_faces) into a single zip archive
(ffpp_faces.zip) for easy upload to Google Drive.

Usage:
    python scripts/pack_data.py
    python scripts/pack_data.py --input-dir data/ffpp_faces --output-zip ffpp_faces.zip
"""

import argparse
import os
import sys
import zipfile
from pathlib import Path
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(
        description="Pack face crops into a zip archive for Google Drive upload."
    )
    parser.add_argument(
        "--input-dir",
        "--input_dir",
        type=str,
        default="data/ffpp_faces",
        help="Source directory containing real/ and fake/ face crops (default: data/ffpp_faces).",
    )
    parser.add_argument(
        "--output-zip",
        "--output_zip",
        type=str,
        default="ffpp_faces.zip",
        help="Destination zip archive path (default: ffpp_faces.zip).",
    )
    parser.add_argument(
        "--compression",
        choices=["deflate", "store"],
        default="deflate",
        help="Compression method: 'deflate' (standard) or 'store' (fast, no re-compression of jpegs).",
    )
    return parser.parse_args()


def format_bytes(size: int) -> str:
    """Format bytes into human-readable string."""
    for unit in ["B", "KB", "MB", "GB"]:
        if size < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} TB"


def main():
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_zip = Path(args.output_zip)

    if not input_dir.exists():
        print(f"[Error] Input directory '{input_dir}' does not exist.", file=sys.stderr)
        sys.exit(1)

    print("=" * 60)
    print(" DeepScan: Packaging Face Dataset")
    print("=" * 60)
    print(f"Input Directory  : {input_dir.resolve()}")
    print(f"Output Archive   : {output_zip.resolve()}")
    print(f"Compression Mode : {args.compression}")

    # Gather all image files
    valid_exts = {".jpg", ".jpeg", ".png"}
    files_to_pack = []
    total_uncompressed_bytes = 0

    for root, _, files in os.walk(input_dir):
        for f in files:
            p = Path(root) / f
            if p.suffix.lower() in valid_exts:
                files_to_pack.append(p)
                total_uncompressed_bytes += p.stat().st_size

    if not files_to_pack:
        print(f"\n[Warning] No face images found in '{input_dir}'. Nothing to pack.", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(files_to_pack)} image(s) ({format_bytes(total_uncompressed_bytes)} total).")
    print("Packing files into zip archive...")

    compress_type = (
        zipfile.ZIP_DEFLATED if args.compression == "deflate" else zipfile.ZIP_STORED
    )

    output_zip.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(output_zip, "w", compression=compress_type) as zf:
        for file_path in tqdm(files_to_pack, desc="Compressing", unit="file"):
            # arcname is relative to input_dir (e.g. 'real/001_0010.jpg')
            arcname = file_path.relative_to(input_dir)
            zf.write(file_path, arcname=str(arcname))

    zip_size = output_zip.stat().st_size
    ratio = (zip_size / total_uncompressed_bytes * 100.0) if total_uncompressed_bytes > 0 else 0.0

    print("\n" + "=" * 60)
    print(f"Packaging complete!")
    print(f"Archive saved to : {output_zip.resolve()}")
    print(f"Packed Files     : {len(files_to_pack)}")
    print(f"Uncompressed Size: {format_bytes(total_uncompressed_bytes)}")
    print(f"Archive Size     : {format_bytes(zip_size)} ({ratio:.1f}% of original)")
    print("\nNext Step for Colab Training:")
    print(f"  1. Upload '{output_zip.name}' to your Google Drive (e.g. MyDrive/{output_zip.name}).")
    print("  2. Run scripts/colab_train.ps1 (or .sh) in real mode.")
    print("=" * 60)


if __name__ == "__main__":
    main()
