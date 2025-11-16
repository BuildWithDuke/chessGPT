#!/usr/bin/env python3
"""
Main training script for the chess model.
Run the full pipeline: supervised learning -> self-play RL
"""
import argparse
import torch
from pathlib import Path

from src.training import train_supervised, train_selfplay


def main():
    parser = argparse.ArgumentParser(description='Train chess model')
    parser.add_argument('--mode', type=str, required=True,
                       choices=['supervised', 'selfplay', 'both'],
                       help='Training mode')
    parser.add_argument('--pgn', type=str,
                       help='Path to PGN file for supervised learning')
    parser.add_argument('--dataset', type=str,
                       help='Path to saved dataset for supervised learning')
    parser.add_argument('--checkpoint', type=str,
                       help='Path to checkpoint to resume from')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                       help='Path to config file')

    args = parser.parse_args()

    if args.mode in ['supervised', 'both']:
        print("\n" + "="*60)
        print("PHASE 1: SUPERVISED LEARNING")
        print("="*60)

        if not args.pgn and not args.dataset:
            print("ERROR: Must provide --pgn or --dataset for supervised learning")
            return

        train_supervised(
            config_path=args.config,
            pgn_path=args.pgn,
            dataset_path=args.dataset
        )

        # Use the best supervised model for self-play
        supervised_checkpoint = 'models/supervised_best.pt'
    else:
        supervised_checkpoint = args.checkpoint

    if args.mode in ['selfplay', 'both']:
        print("\n" + "="*60)
        print("PHASE 2: SELF-PLAY REINFORCEMENT LEARNING")
        print("="*60)

        if not supervised_checkpoint or not Path(supervised_checkpoint).exists():
            print(f"ERROR: Checkpoint {supervised_checkpoint} not found")
            return

        train_selfplay(
            config_path=args.config,
            checkpoint_path=supervised_checkpoint
        )


if __name__ == '__main__':
    main()
