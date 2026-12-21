"""MY_docparse application package."""

import os

# Disable PaddlePaddle oneDNN/MKL-DNN on CPU to prevent fused_conv2d NotFoundError on Windows.
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("FLAGS_enable_mkldnn", "0")

# On Windows, importing torch before paddle/paddleocr avoids a WinError 127
# DLL load-order conflict on torch\lib\shm.dll.
try:
    import torch  # noqa: F401
except Exception:
    pass
