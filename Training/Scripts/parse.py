DATASETS_FULL_PATH = "../Datasets/Full"
DATASETS_PARTIAL_PATH = "../Datasets/Partial"
PARSED_FULL_PATH = "../Parsed/Full"
PARSED_PARTIAL_PATH = "../Parsed/Partial"

MAX_CHUNK_SIZE = 2000000

EOS_MARKER = "<ENDOFTEXT>"

VERBOSE_FLAG = False

import pyarrow.parquet as pq
from tqdm import tqdm
from pathlib import Path
import os
import json

def parse_section(sections, level=2):

    markdown = ""

    if isinstance(sections, str):
        sections = json.loads(sections)

    if sections == None:
        return markdown

    for section in sections:

        if section == None:
            continue

        if isinstance(section, str):
            section = json.loads(section)

        if section.get("type","") != "section":
            continue

        name = section.get("name", "")

        markdown += f"{'#' * level} {name}\n\n"

        for part in section.get("has_parts", []):
            if isinstance(part, str):
                part = json.loads(part)
            part_type = part.get("type", "")

            if part_type == "paragraph":
                markdown += part.get("value", "") + "\n\n"

            
            markdown += parse_section([part], level+1)

    return markdown

def parse_files(files: list[Path], results_directory):
    
    first_file = True
    total_records = 0
    chunk_counter = 0

    output = ""

    for file in files:

        if not file.is_file() or not file.suffix == ".parquet":
            continue

        print(f"Parsing {file}")

        parquet_file = pq.ParquetFile(file)
        parquet_table = parquet_file.read(
            columns=["name", "abstract", "sections", "in_language"]
        )

        if VERBOSE_FLAG and first_file:
            print(f"Schema:\n{parquet_file.schema}")
            example = parquet_file.read_row_group(0).slice(0, 1).to_pylist()
            print(f"First entry:\n{example}")
 
        total_records += parquet_file.metadata.num_rows

        data = parquet_table.to_pylist()
        

        for entry in data:
            output += f"# {entry["name"]}\n\n"
            output += parse_section(entry["sections"])
            output += EOS_MARKER + "\n"

        if len(output) > MAX_CHUNK_SIZE:
            file = open(f"{results_directory}/{str(chunk_counter)}.cluster", "w", encoding="utf-8")
            file.write(output)
            file.close()
            output = ""
            chunk_counter+=1

        print(f"Output in buffer {len(output)}")

        del parquet_file
        first_file = False

    if len(output) > 0:
        file = open(f"{results_directory}/{str(chunk_counter)}.cluster", "w", encoding="utf-8")
        file.write(output)
        file.close()

    if first_file:
        print("No files found in this directory, will not change the resulting directory")
    else:
        print(f"Total records found: {total_records}")
    


full_path_files = [f for f in Path(DATASETS_FULL_PATH).iterdir() if f.is_file()]
partial_path_files = [f for f in Path(DATASETS_PARTIAL_PATH).iterdir() if f.is_file()]

print("Select one")
choice = -1

while choice < 1 or choice > 2:
    print(
        "1 | Parse the Full directory\n" \
        "2 | Parse the Partial Directory")
    choice = int(input())
match choice:
    case 1:
        parse_files(full_path_files, PARSED_FULL_PATH)
        pass
    case 2:
        parse_files(partial_path_files, PARSED_PARTIAL_PATH)
        pass
