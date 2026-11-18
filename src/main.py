import argparse

from .pipeline import run_pipeline

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--out', default='outputs/cp3')
    parser.add_argument('--depth-file')
    parser.add_argument('--focus', nargs=2, type=int)
    parser.add_argument('--max-size', type=int, default=640)
    parser.add_argument('--frames', type=int, default=17)
    parser.add_argument('--fps', type=int, default=12)
    parser.add_argument('--shift', type=float, default=12)
    parser.add_argument('--strength', type=float, default=0.6)
    parser.add_argument('--inpaint', choices=['telea', 'ns', 'propagate', 'plate'], default='telea')
    parser.add_argument('--no-refine', action='store_true')
    args = parser.parse_args()

    settings = {
        'out': args.out,
        'depth_file': args.depth_file,
        'focus': args.focus,
        'max_size': args.max_size,
        'frames': args.frames,
        'fps': args.fps,
        'shift': args.shift,
        'strength': args.strength,
        'inpaint': args.inpaint,
        'refine': not args.no_refine,
    }

    result = run_pipeline(args.input, settings)
    print('Finished:', result['video'])
    print('Frames:', result['frames'])
    print('Time:', result['runtime_s'], 's')


if __name__ == '__main__':
    main()