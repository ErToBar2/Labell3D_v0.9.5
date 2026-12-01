"""Maintained stage implementation; called by both notebook and reviewer."""
from .common import *


def dump_yaml(path,data):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(yaml.safe_dump(data,sort_keys=False),encoding='utf-8')


