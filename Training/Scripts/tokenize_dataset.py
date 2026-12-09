"""Export BPE token IDs as little-endian uint16 files (optional offline utility).

The C training programs still read .cluster text and encode it directly.
"""
import argparse
from pathlib import Path
import array
import sys
from bpe import BPE, read_vocab, EOS_TOKEN

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('subset', choices=['full', 'partial'], nargs='?', default='partial')
    parser.add_argument('--input', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    source = args.input or ROOT / 'Training' / 'Parsed' / args.subset.capitalize()
    target = args.output or ROOT / 'Training' / 'Tokenized' / args.subset.capitalize()
    target.mkdir(parents=True, exist_ok=True)
    tokenizer = BPE(read_vocab(ROOT / 'Training' / 'bpe_merges.txt'))
    files = sorted(source.glob('*.cluster'))
    if not files:
        parser.error(f'No .cluster files in {source}')
    total = 0
    for file in files:
        ids = array.array('H', tokenizer.encode(file.read_bytes()))
        if ids and ids[-1] != EOS_TOKEN:
            ids.append(EOS_TOKEN)
        if sys.byteorder != 'little':
            ids.byteswap()
        with (target / (file.stem + '.bin')).open('wb') as out:
            ids.tofile(out)
        total += len(ids)
        print(f'{file.name}: {len(ids):,} tokens')
    print(f'Total: {total:,} tokens')


if __name__ == '__main__':
    main()
