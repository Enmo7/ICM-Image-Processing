# scripts/analysis — where a learned codec spends its bits

Explains results instead of producing new rate-accuracy points. Nothing here trains a
model or chooses a setting, so it may read the test split as well as val.

| File | Role |
| --- | --- |
| `bit_map.py` | Bits per pixel from the model's latent likelihoods (y at 16x16, z at 64x64), the region each pixel belongs to (background, tiny, small, medium, large; smallest box wins, crowd boxes are background), and the sums per region. Tested in `tests/test_bit_map.py`. |
| `where_bits_go.py` | Runs `bit_map.py` over a split for several models; one JSON per model in `results/coco/bits/<split>/`. GPU, about 25 s per model for 100 images. |
| `bits_table.py` | Tables: share of bits and bit density per region, and for a pair of models the change in density and where the extra bits go, with 95% bootstrap intervals. |
| `run_where_bits.sh` | Every MSE, fine-tuned and second-look model, on val and test. |

Reading the numbers:

- **density** = bits per pixel inside the region / bits per pixel of the whole image. 1.0
  means the region gets exactly its area's share. It is comparable across models of
  different rate.
- The bits are the model's own estimate, not the coded file: 0.3169 bpp against 0.3173
  coded for the MSE model at q3 on val.
- A tiny box is smaller than one latent cell (16x16), so its density is that of the cells
  around it. The map cannot place bits inside a cell.

```bash
bash scripts/analysis/run_where_bits.sh
python scripts/analysis/bits_table.py --split val --models mse_q3 g00_q3 g10_q3 \
    --pair g00_q3 g10_q3 --pair v2_task_g00 v2_task_g10
```
