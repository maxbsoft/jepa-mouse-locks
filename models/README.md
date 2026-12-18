# Trained models

Weights are not stored in git. They live on Hugging Face: https://huggingface.co/maxbsoft/jepa-mouse-locks

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('maxbsoft/jepa-mouse-locks', local_dir='models', allow_patterns='*.pt')"
```

| file | experiment | what it is |
|---|---|---|
| `world13_pretrained_s10.pt` | EXP-0006 | 13×13 world, masked pretraining + action predictor, seed 10. The default model of `world13/serve_live.py` |
| `world13_hier_s5h2.pt` | EXP-0003 | 13×13 world, trained from scratch, stage 2 with event replay (jump / reach models for the hierarchical planner) |
| `mouse64_pixel_noise0_s0.pt` | EXP-0007 | 64×64 pixel world model, no wall noise (100/90/80% on the exam) |
| `mouse64_pixel_noise1_s0.pt` | EXP-0007 | the same with wall noise (0% on the exam) |
| `mouse64_jepa_noise0_s0.pt` | EXP-0007 | best 64×64 JEPA (lr 2e-4), no wall noise |
| `mouse64_jepa_noise1_s0.pt` | EXP-0007 | best 64×64 JEPA (lr 2e-4), wall noise |

Each file is a `torch.save` dict with the weights and the training arguments. Evaluate a 64×64 model with
`cd mouse_locks && python wm64.py eval --out <dir with model.pt> --test data/test.npz`.
