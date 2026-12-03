from . import eh, kquant, zn4

LOSSLESS = {"zn4": zn4, "eh": eh}                         # lzllm's compression formats (encode + decode)
FORMATS = {**LOSSLESS, **kquant.FORMATS}                  # + GGUF Q4_K / Q5_K / Q6_K / Q8_0 (lossy, run as given)
