#!/usr/bin/env python3
"""Train Stage 1: PLC and luminance response library."""

import sys

from train_stages import main


if __name__ == "__main__":
    sys.argv = [sys.argv[0], "--stage", "stage1", *sys.argv[1:]]
    main()
