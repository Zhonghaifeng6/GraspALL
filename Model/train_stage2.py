#!/usr/bin/env python3
"""Train Stage 2: structural response library."""

import sys

from train_stages import main


if __name__ == "__main__":
    sys.argv = [sys.argv[0], "--stage", "stage2", *sys.argv[1:]]
    main()
