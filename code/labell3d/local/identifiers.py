"""Filesystem-safe bridge keys independent of display names and local paths."""
import re


def bridge_identifier(value,fallback='bridge'):
    slug=re.sub(r'[^A-Za-z0-9_.-]+','-',str(value or '')).strip('.-_')
    return slug or 'bridge-'+re.sub(r'[^A-Za-z0-9]','',str(fallback))[:12]
