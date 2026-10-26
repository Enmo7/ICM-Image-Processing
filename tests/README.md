# tests/ - checks with known answers

Every test builds data whose correct result is known in advance, so a failure points at
the harness, not at the data.

| File | Checks |
| --- | --- |
| `synth.py` | Helper: images with exactly one tiny, small, medium and large object each |
| `test_evaluation.py` | AP = 1 for perfect detections; missing tiny objects hit only tiny bins; resampling matches |
| `test_bdrate.py` | Half the bits -> -50%, double -> +100%, no overlap -> NaN, non-monotonic points dropped |
| `test_bootstrap.py` | A codec at half the rate gives -50% with every draw agreeing; groups respected |

Run: `.venv\Scripts\python -m pytest` from the project root.
