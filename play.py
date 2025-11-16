#!/usr/bin/env python3
"""
Play against the trained model or evaluate it.
"""
import argparse
import torch
import yaml

from src.network import create_model
from src.utils import play_interactive, evaluate_vs_random, model_vs_model


def load_model(checkpoint_path, config_path='configs/config.yaml'):
    """Load trained model from checkpoint."""
    with open(config_path) as f:
        config = yaml.safe_load(f)

    model = create_model(config['model'])

    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])

    return model, config


def main():
    parser = argparse.ArgumentParser(description='Play chess with trained model')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--mode', type=str, default='play',
                       choices=['play', 'eval', 'compare'],
                       help='Mode: play interactively, eval vs random, or compare two models')
    parser.add_argument('--color', type=str, default='white',
                       choices=['white', 'black'],
                       help='Your color (for interactive play)')
    parser.add_argument('--num-games', type=int, default=100,
                       help='Number of games for evaluation')
    parser.add_argument('--simulations', type=int, default=400,
                       help='MCTS simulations per move')
    parser.add_argument('--checkpoint2', type=str,
                       help='Second model checkpoint (for compare mode)')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                       help='Path to config file')

    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model, config = load_model(args.checkpoint, args.config)

    if args.mode == 'play':
        print(f"\nLoaded model from {args.checkpoint}")
        play_interactive(
            model,
            device=device,
            num_simulations=args.simulations,
            model_color='black' if args.color == 'white' else 'white'
        )

    elif args.mode == 'eval':
        print(f"\nLoaded model from {args.checkpoint}")
        evaluate_vs_random(
            model,
            num_games=args.num_games,
            device=device,
            num_simulations=args.simulations
        )

    elif args.mode == 'compare':
        if not args.checkpoint2:
            print("ERROR: Must provide --checkpoint2 for compare mode")
            return

        print(f"\nLoading model 1 from {args.checkpoint}")
        model1 = model

        print(f"Loading model 2 from {args.checkpoint2}")
        model2, _ = load_model(args.checkpoint2, args.config)

        model_vs_model(
            model1,
            model2,
            num_games=args.num_games,
            device=device,
            num_simulations=args.simulations
        )


if __name__ == '__main__':
    main()
