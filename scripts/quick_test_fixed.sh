#!/bin/bash
# 快速测试修复后的训练（小规模）

cd /home/admin/lyuyuhuan/LLaDA

echo "=========================================="
echo "快速测试：修复后的 Order Learning"
echo "=========================================="

python order_learning/scripts/train.py \
    --seq_len 3 \
    --batch_size 64 \
    --total_epochs 20 \
    --mdm_warmup_epochs 10 \
    --mdm_lr 1e-3 \
    --policy_lr 0.01 \
    --hidden_dim 64 \
    --num_layers 2 \
    --num_heads 2 \
    --grad_clip 1.0 \
    --output_dir ./order_learning/outputs/quick_test_fixed \
    --log_interval 5

echo ""
echo "=========================================="
echo "测试完成！检查日志："
echo "  cat order_learning/outputs/quick_test_fixed/train.log"
echo ""
echo "关键指标："
echo "  - Policy Loss 应该在变化（不再恒定）"
echo "  - swap_logits_grad_norm 应该 > 0.001"
echo "  - expected_loss 应该逐渐下降"
echo "=========================================="
