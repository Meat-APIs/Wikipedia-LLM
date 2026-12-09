"""Train BPE on .cluster files and regenerate the shared C vocabulary."""
import argparse
from pathlib import Path
from bpe import train, write_vocab, read_vocab, write_header

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='+', type=Path, help='.cluster files or directories')
    parser.add_argument('--vocab-size', type=int, default=1024)
    parser.add_argument('--max-bytes', type=int, default=4_000_000, help='training sample limit (0 = all)')
    args = parser.parse_args()
    files = sorted(set(f for path in args.inputs for f in (path.glob('*.cluster') if path.is_dir() else [path])))
    if not files:
        parser.error('No input files')

    def chunks():
        remaining = args.max_bytes
        for file in files:
            if args.max_bytes and remaining <= 0:
                break
            with file.open('rb') as stream:
                data = stream.read(remaining if args.max_bytes else -1)
            remaining -= len(data)
            yield data
    merges = train(chunks(), args.vocab_size)
    if not merges:
        parser.error('Training data contains no repeated pairs')
    vocab = ROOT / 'Training' / 'bpe_merges.txt'
    write_vocab(merges, vocab)
    write_header(read_vocab(vocab), ROOT / 'Shared' / 'bpe_vocab.h')
    print(f'Trained {257 + len(merges)} tokens ({len(merges)} merges)')


if __name__ == '__main__':
    main()
