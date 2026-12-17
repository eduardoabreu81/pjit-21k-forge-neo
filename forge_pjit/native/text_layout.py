# P-JiT 21K support for Forge Neo
# What the P-JiT text encoder reads of Qwen3.5 4B, on both Forges: the layers and the chat template with thinking off.

TEXT_LAYERS = [7, 15, 27]
TEMPLATE = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
