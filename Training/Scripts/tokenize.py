from pathlib import Path
import numpy as np

PARSED_FULL_PATH = "../Parsed/Full"
PARSED_PARTIAL_PATH = "../Parsed/Partial"

TOKENIZED_FULL_PATH = "../Tokenized/Full"
TOKENIZED_PARTIAL_PATH = "../Tokenized/Partial"

EOS_MARKER = b"<ENDOFTEXT>"
EOS_TOKEN = 256
VOCAB_SIZE = 257

# text should be provided as bytes
def encode(text):
    tokens = []

    parts = text.split(EOS_MARKER)

    for i, part in enumerate(parts):
        tokens.extend(part)

        if i < len(parts) - 1:
            tokens.append(EOS_TOKEN)

    return np.array(tokens, dtype="<u4")

def tokenize_files(files, result_directory):
	first_file = True
	totatal_tokens = 0

	for file in files:
		if not file.is_file() or file.suffix != ".cluster":
			continue

		print(f'Tokenizing {file}')

		text = file.read_bytes()
		tokens = encode(text)

		tokens.tofile(f'{results_directory}/{file.stem}.bin')
		
		total_tokens += len(tokens)

		printf(f'Generated {len(tokens)} tokens')

	print(f'Total tokens generated: {total_tokens}')

full_path_files = [f for f in Path(DATASETS_FULL_PATH).iterdir() if f.is_file()]
partial_path_files = [f for f in Path(DATASETS_PARTIAL_PATH).iterdir() if f.is_file()]

print("Select one")
choice = -1

while choice < 1 or choice > 2:
    print(
        "1 | Tokenize the Full directory\n" \
        "2 | Tokenize the Partial Directory")
    choice = int(input())

match choice:
    case 1:
        tokenize_files(full_path_files, PARSED_FULL_PATH)
        pass
    case 2:
        tokenize_files(partial_path_files, PARSED_PARTIAL_PATH)
        pass
