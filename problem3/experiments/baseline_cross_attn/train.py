"""训练入口：训练循环（MSE + λ·CE，bf16 AMP）、valid MAE 早停、保存 best.pt。阶段 3 实现。

用法: python experiments/baseline_cross_attn/train.py --config experiments/baseline_cross_attn/configs/default.yaml
"""
