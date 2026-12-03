import argparse

from engine.trainer import train
from utils.runtime import load_config


def main():
    parser = argparse.ArgumentParser(description='Standard 20-frame AIR/Div DFR training')
    parser.add_argument('-f', '--config', default='configs/standard.yml')
    parser.add_argument('--resume', help='Package-relative last_checkpoint.pth')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    train(load_config(args.config), args.device, args.resume)


if __name__ == '__main__':
    main()
