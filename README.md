# Chess ML Hackathon

AlphaZero-style chess engine using supervised learning + self-play RL.

## Project Structure
```
Chesshacks/
├── src/
│   ├── board/          # Board representation and encoding
│   ├── network/        # ResNet architecture (policy + value heads)
│   ├── mcts/           # Monte Carlo Tree Search
│   ├── training/       # Training loops (supervised + self-play)
│   └── utils/          # Playing and evaluation utilities
├── data/               # Training data (PGN files, datasets)
├── models/             # Saved checkpoints
├── configs/            # Configuration files
├── train.py            # Main training script
└── play.py             # Play/evaluate script
```

## Quick Start

### 1. Setup
```bash
pip install -r requirements.txt
```

### 2. Get Training Data
Download master-level games from Lichess:
```bash
# Visit https://database.lichess.org/
# Download a monthly PGN (e.g., lichess_db_standard_rated_2024-01.pgn.zst)
# Extract it:
unzstd lichess_db_standard_rated_2024-01.pgn.zst

# Move to data directory
mv lichess_db_standard_rated_2024-01.pgn data/
```

Or use smaller databases from: https://www.pgnmentor.com/files.html

### 3. Train the Model

**Option A: Full pipeline (supervised + self-play)**
```bash
python train.py --mode both --pgn data/your_games.pgn
```

**Option B: Step by step**
```bash
# Step 1: Supervised learning (1-2 days)
python train.py --mode supervised --pgn data/your_games.pgn

# Step 2: Self-play RL (2-3 days)
python train.py --mode selfplay --checkpoint models/supervised_best.pt
```

### 4. Play Against Your Model
```bash
# Interactive play
python play.py --checkpoint models/supervised_best.pt --mode play --color white

# Evaluate vs random
python play.py --checkpoint models/supervised_best.pt --mode eval --num-games 100

# Compare two models
python play.py --checkpoint models/supervised_best.pt --checkpoint2 models/selfplay_iter_10.pt --mode compare
```

## Configuration

Edit `configs/config.yaml` to adjust:
- **Model size**: `num_blocks` (10-20), `num_channels` (128-256)
- **Training**: batch sizes, learning rates, epochs
- **MCTS**: `mcts_simulations` (400-800), `temperature`
- **Device**: `cuda` or `cpu`

## Training Tips

### Supervised Learning
- **Data quality > quantity**: 50k master games (2000+ Elo) is enough
- **Training time**: ~6-12 hours on GPU for 20 epochs
- **Expected accuracy**: 40-50% top-1 move accuracy
- **When to stop**: When validation loss plateaus

### Self-Play RL
- **Start from supervised**: Don't train from scratch
- **Patience**: First few iterations may not improve much
- **Monitor**: Watch win rates in self-play games
- **Iteration time**: ~2-4 hours per iteration (1000 games + training)
- **Breakthrough**: Usually happens around iteration 5-10

### Resource Management
- **Reduce MCTS simulations** (200-400) if too slow
- **Lower batch size** if running out of GPU memory
- **Use fewer ResNet blocks** (8-10) for faster training
- **Enable mixed precision** for speed (modify model code)

## How It Works

### Architecture
- **Input**: 20x8x8 tensor (piece positions, castling rights, en passant, etc.)
- **Backbone**: ResNet with 10 residual blocks
- **Heads**:
  - Policy head: 4096 move logits (64x64 from-to squares)
  - Value head: Position evaluation in [-1, 1]

### MCTS (Monte Carlo Tree Search)
1. **Selection**: Traverse tree using UCB (upper confidence bound)
2. **Expansion**: Add new node to tree
3. **Evaluation**: Neural network evaluates position
4. **Backup**: Propagate value up the tree

### Training Phases
1. **Supervised (Imitation)**: Learn from master games
   - Loss = CrossEntropy(moves) + MSE(results)

2. **Self-Play (Discovery)**: Improve via reinforcement learning
   - Generate games using MCTS
   - Loss = KL-div(improved_policy) + MSE(game_results)

## Troubleshooting

**Out of memory?**
- Reduce `batch_size` in config
- Use fewer `num_simulations` for MCTS
- Smaller model: reduce `num_blocks` or `num_channels`

**Training too slow?**
- Reduce `mcts_simulations` (min 200)
- Use fewer games per iteration
- Check GPU utilization with `nvidia-smi`

**Model plays poorly?**
- Need more supervised training data
- Check move accuracy is >40%
- Verify legal move masking works
- Try more MCTS simulations during play

**Self-play not improving?**
- Normal for first few iterations
- Check replay buffer has diverse positions
- Ensure temperature schedule is working
- May need longer training

## Competition Deployment

For the hackathon competition:
1. **Save your best model**: `models/selfplay_iter_X.pt`
2. **Optimize inference**: Reduce MCTS simulations if time-limited
3. **Add opening book**: Use known good openings for first 5-10 moves
4. **Test thoroughly**: Play vs random, vs older versions
5. **Document**: Note which checkpoint performs best

## Next Steps / Improvements

- **Larger model**: 15-20 ResNet blocks
- **More data**: Train on millions of games
- **Opening book**: Database of master openings
- **Endgame tablebases**: Perfect play in simple endgames
- **Parallel self-play**: Multiple workers generating games
- **Hyperparameter tuning**: Grid search learning rates, MCTS params
