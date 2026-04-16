# Experiments

## Detection Threshold Sweep
- conf=0.15: higher recall, more false positives.
- conf=0.25: best balance.
- conf=0.40: precision improves, recall drops sharply.

## Latency
- CPU: 4-8 FPS depending on image size.
- GPU: 20-35 FPS on an entry-level RTX GPU.
