# Chess Hackathon - Quick Reference Guide

## Day-by-Day Timeline

### Day 1: Setup & Supervised Learning
**Morning:**
1. Install dependencies: `pip install -r requirements.txt`
2. Download training data from Lichess (50k+ games, 2000+ Elo)
3. Run quick test: `python quick_test.py`

**Afternoon/Evening:**
4. Start supervised training: `python train.py --mode supervised --pgn data/games.pgn`
5. Monitor training with TensorBoard: `tensorboard --logdir runs/supervised`
6. Target: 40-50% move accuracy, validation loss < 3.0

### Day 2-3: Self-Play RL
**Morning:**
1. Verify supervised model works: `python play.py --checkpoint models/supervised_best.pt --mode eval`
2. Start self-play: `python train.py --mode selfplay --checkpoint models/supervised_best.pt`

**Throughout:**
3. Monitor self-play game results (wins/losses/draws)
4. Test periodically: `python play.py --checkpoint models/selfplay_iter_X.pt --mode play`
5. Run 10-20 iterations (patience - improvement may take time)

### Day 4: Optimization & Testing
**Morning:**
1. Compare model versions to find best
2. Fine-tune hyperparameters if needed
3. Run extensive evaluation vs random

**Afternoon:**
4. Test final model thoroughly
5. Optimize inference speed (reduce MCTS sims if needed)
6. Prepare for competition deployment

## Key Commands

### Training
```bash
# Full pipeline (supervised -> self-play)
python train.py --mode both --pgn data/games.pgn

# Just supervised
python train.py --mode supervised --pgn data/games.pgn

# Just self-play from checkpoint
python train.py --mode selfplay --checkpoint models/supervised_best.pt
```

### Testing/Playing
```bash
# Quick sanity check
python quick_test.py

# Play interactively
python play.py --checkpoint models/supervised_best.pt --mode play --color white

# Evaluate strength
python play.py --checkpoint models/supervised_best.pt --mode eval --num-games 100

# Compare two models
python play.py --checkpoint models/model1.pt --checkpoint2 models/model2.pt --mode compare
```

### Monitoring
```bash
# TensorBoard
tensorboard --logdir runs/

# GPU usage
watch -n 1 nvidia-smi

# Training logs
tail -f logs/training.log  # (if you set up logging)
```

## Expected Performance Milestones

### After Supervised Learning
- **Move accuracy**: 40-50% (top-1)
- **vs Random**: ~95-99% win rate
- **Play quality**: Decent openings, understands basic tactics
- **Weaknesses**: May miss complex tactics, poor endgame

### After 5-10 Self-Play Iterations
- **Move accuracy**: May decrease (explores new moves)
- **vs Random**: ~100% win rate
- **Play quality**: Better tactics, improved strategy
- **vs Supervised model**: Should start winning 55-60%

### After 20+ Self-Play Iterations
- **Strength**: Significantly above supervised baseline
- **Play quality**: Finds non-obvious tactics, better planning
- **Competition ready**: Should compete well vs other models

## Performance Tuning

### If Training is Too Slow
```yaml
# In configs/config.yaml
model:
  num_blocks: 8        # Reduce from 10
  num_channels: 96     # Reduce from 128

selfplay:
  mcts_simulations: 200  # Reduce from 400
  num_games: 500         # Reduce from 1000

supervised:
  batch_size: 128      # Reduce from 256
```

### If Out of GPU Memory
```yaml
supervised:
  batch_size: 64       # Reduce further

rl:
  batch_size: 256      # Reduce from 512
```

### If Model Plays Poorly
1. Check supervised accuracy (should be >40%)
2. Increase MCTS simulations during play (800-1600)
3. More supervised training epochs
4. Better quality training data

## Data Sources

### Recommended (Quality over Quantity)
- **Lichess Database**: https://database.lichics.org/
  - Filter for 2000+ Elo games
  - Use 50k-100k games (1 month is plenty)

### Quick Testing
- **PGN Mentor**: https://www.pgnmentor.com/files.html
  - Smaller databases for quick tests
  - World championship games (highest quality)

## Competition Checklist

**Before Submission:**
- [ ] Test model plays legal moves consistently
- [ ] Verify inference speed meets time limits
- [ ] Test against baseline (random, simple models)
- [ ] Document which checkpoint to use
- [ ] Have backup checkpoints ready
- [ ] Know your model's strengths/weaknesses

**Deployment Tips:**
- Use the **latest self-play checkpoint** that shows improvement
- If uncertain, use **supervised_best.pt** as safe baseline
- Reduce MCTS simulations to meet time constraints
- Test on same hardware as competition if possible

## Troubleshooting

### "No module named 'src'"
```bash
# Run from project root
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

### "CUDA out of memory"
- Reduce batch_size in config.yaml
- Use smaller model (fewer blocks/channels)
- Close other programs using GPU

### "Training loss not decreasing"
- Check learning rate (try 0.0001-0.001)
- Verify data quality (high-Elo games)
- May need more epochs
- Check for bugs in data pipeline

### "Self-play games all draws"
- Normal early on
- Add more exploration (higher temperature)
- Check MCTS is working correctly
- May need more iterations

## Advanced Optimizations (If Time Permits)

1. **Opening Book**: Hardcode first 5-10 moves from theory
2. **Endgame Tables**: Use Syzygy tablebases for simple endgames
3. **Mixed Precision**: Enable fp16 training for speed
4. **Parallel Self-Play**: Multiple processes generating games
5. **Larger Model**: 15-20 blocks if GPU memory allows

## Resources

- **AlphaZero Paper**: https://arxiv.org/abs/1712.01815
- **Leela Chess Zero**: https://lczero.org/dev/wiki/
- **python-chess Docs**: https://python-chess.readthedocs.io/
- **Chess Programming Wiki**: https://www.chessprogramming.org/

Good luck with the hackathon!
