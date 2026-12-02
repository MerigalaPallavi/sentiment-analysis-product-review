#!/usr/bin/env python3
# REDUCE: input is sorted by key, so identical reviews are adjacent -> keep one (distributed de-duplication)
import sys
last = None
for line in sys.stdin:
    k = line.split("\t", 1)[0]
    if k != last:
        sys.stdout.write(line); last = k
