#!/usr/bin/env python
"""Fetch the four HiTEA reaction-class CSVs (King-Smith et al., 2024) from
https://github.com/emmaking-smith/HiTEA.

Usage:
    python download_hitea.py
"""

import os
import sys
import logging

import requests

from config import RAW_DIR, HITEA_GITHUB_RAW, HITEA_FILES

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    failures = []

    for key, filename in HITEA_FILES.items():
        url = f"{HITEA_GITHUB_RAW}/{filename}"
        out_path = os.path.join(RAW_DIR, filename)

        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            logger.info(f"Already present, skipping: {out_path}")
            continue

        logger.info(f"Downloading {url}")
        try:
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            with open(out_path, 'wb') as f:
                f.write(resp.content)
            logger.info(f"  Saved {out_path} ({len(resp.content)} bytes)")
        except Exception as e:
            logger.error(f"  FAILED: {e}")
            failures.append(filename)

    if failures:
        logger.error(f"Failed to download: {failures}")
        sys.exit(1)

    logger.info("All HiTEA files present.")


if __name__ == '__main__':
    main()
