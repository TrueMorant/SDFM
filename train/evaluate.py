import argparse

from engine.evaluator import evaluate
from models import UNetSeeInDark
from utils.runtime import load_config, load_model, relative_path, save_json


def main():
    parser = argparse.ArgumentParser(description='Fixed same-ISO dark reference, sqrt2 and optional TTA')
    parser.add_argument('-f', '--config', default='configs/standard.yml')
    parser.add_argument('--checkpoint', default='outputs/standard/best_model.pth')
    parser.add_argument('--output', default='outputs/standard/test_metrics.json')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    destination = relative_path(args.output)
    if destination.exists():
        raise FileExistsError('Metric output exists; choose another relative output path')
    config = load_config(args.config)
    model = UNetSeeInDark(config['model']['features']).to(args.device)
    load_model(model, relative_path(args.checkpoint))
    result = evaluate(model, config, args.device)
    save_json(destination, result)
    print(result['summary'])


if __name__ == '__main__':
    main()
