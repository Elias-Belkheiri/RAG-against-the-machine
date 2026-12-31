"""RAG Against The Machine package."""

import os

# Prevent OpenMP runtime conflicts on macOS with FAISS / PyTorch
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
