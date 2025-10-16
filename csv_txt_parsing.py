# --- SECTION: Import Statements ---
# re: Provides regular expression tools to parse MARC fields (e.g., $a subfields) and extract identifiers like TTL, PPN.
# pandas as pd: Handles tabular data for CSV output, ensuring consistent column order and proper handling of missing values (NA).
# unicodedata: Normalizes Unicode text (NFC) to standardize diacritics in titles, authors, etc.
# csv: Provides constants like QUOTE_ALL for pandas CSV writing.
# os: Provides file system operations, such as checking if the input file exists.
# argparse: Parses command-line arguments to allow user configuration of input/output paths, chunk size, and log level.
import re
import pandas as pd
import unicodedata
import csv
import os
import argparse

# --- SECTION: Global Regex Patterns ---
# Pre-compiled regex patterns for performance, used throughout the script.
# set_pattern: Matches SET line (e.g., "SET: ... TTL: 123 PPN: 456") to extract TTL and PPN identifiers.
# field_pattern: Matches MARC fields (e.g., "245 $a Title") by capturing the three-digit code and content.
# control_pattern: Matches control fields (e.g., "cas a22 c 4500") to skip them without flagging as malformed.
# subfield_pattern: Extracts subfields (e.g., $a, $b) from fields like 245, 773, 830.
# series_a_pattern: Parses 490 $a subfields with indicator 0 or 1 for series data.
# series_v_pattern: Parses 490 $v for volume data.
set_pattern = re.compile(r'SET:.*TTL:\s*(\d+)\s*PPN:\s*(\d+)')
field_pattern = re.compile(r'(\d{3})\s*(.*)')
control_pattern = re.compile(r'^(cas|cam)\s+[ai]\d{2}\s+[a-z]\s+\d{4}\s*$')
subfield_pattern = re.compile(r'\$([a-z])\s*([^$]+)')
series_a_pattern = re.compile(r'490\s*([0-1])\s*\$a\s*([^$]+)')
series_v_pattern = re.compile(r'\$v\s*([^$]+)')

# --- SECTION: Text Cleaning Function ---
# Cleans and standardizes text for consistent output in CSV columns (e.g., 245_1, 100, 856).
# - Normalizes Unicode to NFC for standardized diacritics (e.g., é as one character).
# - Removes problematic control characters (\x98, \x9c, �) from encoding issues.
# - Removes @ characters common in some MARC fields.
# - Ignores '[...]' placeholders common in incomplete MARC records (e.g., 245$n).
# - Strips whitespace for clean CSV data.
# - Returns None for invalid or placeholder text to handle missing values properly.
def clean_text(text):
    if text and text != '[...]':
        text = unicodedata.normalize('NFC', text)
        text = text.replace('\x98', '').replace('\x9c', '').replace('�', '').replace('@', '').strip()
        return text
    return None

# --- SECTION: Volume Order Parsing ---
# Parses volume order from fields like 490$v or 773$q, supporting numeric and non-numeric values.
# - Extracts numeric values (e.g., "2.1", "3") using regex and converts to float for sorting.
# - Returns original value and a note if non-numeric or conversion fails, for manual review.
# - Returns (order, notes) tuple: order is numeric (float) or text, notes flag issues.
# - Used to sort multi-volume works and identify problematic volume designations.
def parse_volume_order(value):
    if not value:
        return None, None
    match = re.search(r'\d+(?:\.\d+)?', value)
    if match:
        try:
            return float(match.group(0)), None
        except ValueError:
            return value, f"Failed to parse numeric volume: {value}"
    else:
        return value, f"Non-numeric volume: {value}"

# --- SECTION: Dynamic MARC Fields Extraction ---
# Extracts all unique three-digit MARC field codes from the input file dynamically.
# - Scans file line by line, skipping empty lines and SET lines.
# - Uses field_pattern to identify field codes, adding them to a set for uniqueness.
# - Handles encoding errors (UnicodeDecodeError) with appropriate error handling.
# - Returns a sorted list of fields.
# - Ensures all relevant fields are processed without hardcoding.
def extract_marc_fields(file_path):
    fields = set()
    try:
        with open(file_path, 'r', encoding='utf-8', errors='replace') as file:
            for line in file:
                line = line.strip()
                if not line or line.startswith('SET:'):
                    continue
                field_match = field_pattern.match(line)
                if field_match:
                    field_code = field_match.group(1)
                    if field_code.isdigit() and len(field_code) == 3:
                        fields.add(field_code)
    except UnicodeDecodeError:
        raise
    return sorted(fields)

# --- SECTION: Record Structure Initialization ---
# Sets up a dictionary for each record with all output columns for consistent CSV structure.
# - Includes TTL, PPN, dynamic MARC fields, and derived fields (e.g., 245_1, is_multi_volume).
# - Derived fields cover titles, volume info, series data, and multi-volume logic.
# - Returns a dict with fields initialized to None and a list of column names for order.
def initialize_record(marc_fields):
    fields = ['TTL', 'PPN'] + marc_fields + [
        '245_1', '245_2', '245_n', '245_p', '490_v', '773_q', '830_a',
        'is_multi_volume', 'volume_order', 'volume_order_notes', 'parent_work_id'
    ]
    return {field: None for field in fields}, fields

# --- SECTION: MARC Record Parsing ---
# Parses a single MARC record from a list of lines into a dictionary.
# - Initializes record with TTL, PPN, and MARC fields (856 as a list for multiple URLs).
# - Extracts TTL/PPN from SET line, validates uniqueness, and handles duplicates or missing IDs.
# - Processes lines: matches fields, handles multi-line content, skips control fields.
# - Returns parsed record and validity flag (False if critical errors occur).
def parse_marc_record(record_lines, marc_fields, seen_ids):
    record = {'TTL': None, 'PPN': None}
    for field in marc_fields:
        record[field] = [] if field == '856' else None
    current_field = None
    field_content = []
    is_valid = True

    for line in record_lines:
        line = line.strip()
        if not line:
            continue
        set_match = set_pattern.match(line)
        if set_match:
            ttl, ppn = set_match.groups()
            if ttl in seen_ids['TTL']:
                is_valid = False
            if ppn in seen_ids['PPN']:
                is_valid = False
            seen_ids['TTL'].add(ttl)
            seen_ids['PPN'].add(ppn)
            record['TTL'], record['PPN'] = ttl, ppn
            break
    if not record['TTL'] or not record['PPN']:
        is_valid = False

    for line in record_lines:
        line = line.strip()
        if not line or set_pattern.match(line):
            continue
        field_match = field_pattern.match(line)
        if field_match:
            if current_field and field_content:
                if current_field == '856':
                    record[current_field].append(' '.join(field_content).strip())
                else:
                    record[current_field] = ' '.join(field_content).strip()
                field_content = []
            current_field = field_match.group(1)
            if current_field in marc_fields:
                field_content.append(field_match.group(2))
            else:
                current_field = None
        elif current_field and line.startswith(' '):
            field_content.append(line.strip())
        elif control_pattern.match(line):
            continue
        else:
            if current_field:
                field_content.append(line)

    if current_field and field_content:
        if current_field == '856':
            record[current_field].append(' '.join(field_content).strip())
        else:
            record[current_field] = ' '.join(field_content).strip()

    if record['856'] == []:
        record['856'] = None

    return record, is_valid

# --- SECTION: Subfield Processing Helper ---
# Processes subfields for a given MARC field, mapping subfield codes to output columns.
# - Applies clean_text to subfield values and assigns to record_to_save.
# - Marks multi-volume records based on specified subfields.
def process_subfields(field, subfields, record_to_save, ttl, field_mappings, multi_volume_fields=None):
    for code, value in subfields:
        cleaned_value = clean_text(value)
        if cleaned_value:
            if code in field_mappings:
                record_to_save[field_mappings[code]] = cleaned_value
            if multi_volume_fields and code in multi_volume_fields:
                record_to_save['is_multi_volume'] = True

# --- SECTION: CSV Writing Helper ---
# Writes a chunk of records to CSV using pandas, handling mode and header.
# - Returns empty list to reset records after writing.
def write_csv_chunk(records, output_csv, column_order, first_chunk):
    df_chunk = pd.DataFrame(records, columns=column_order)
    mode = 'w' if first_chunk else 'a'
    header = first_chunk
    df_chunk.to_csv(
        output_csv,
        mode=mode,
        header=header,
        index=False,
        encoding='utf-8',
        na_rep='NA',
        lineterminator='\n',
        quoting=csv.QUOTE_ALL,
        escapechar='\\'
    )
    return []

# --- SECTION: Single Record Processing ---
# Processes a single MARC record, populates output columns, and applies multi-volume logic.
# - Skips invalid records (e.g., missing TTL/PPN or duplicates).
# - Cleans text and parses subfields for fields like 245, 490, 773, 830.
# - Sets multi-volume flags and parent_work_id based on volume indicators.
# - Writes records to CSV in chunks to manage memory.
def process_single_record(record_lines, marc_fields, defined_fields, column_order, records, chunk_size, output_csv, first_chunk, seen_ids, record_count):
    record, is_valid = parse_marc_record(record_lines, marc_fields, seen_ids)
    if not is_valid:
        return first_chunk, records, record_count

    record_to_save = dict(defined_fields)
    record_to_save.update({'TTL': record['TTL'], 'PPN': record['PPN']})

    is_multi_volume = False
    volume_order = None
    volume_order_notes = None
    parent_work_id = None
    has_volume_number = False

    for field in marc_fields:
        if record[field]:
            if field == '856' and isinstance(record[field], list):
                cleaned_urls = [clean_text(url) for url in record[field] if url]
                field_content = ';'.join(cleaned_urls) if cleaned_urls else None
            else:
                field_content = clean_text(record[field])

            if field == '245':
                subfields = subfield_pattern.findall(record[field])
                process_subfields(
                    field, subfields, record_to_save, record['TTL'],
                    {'a': '245_1', 'b': '245_2', 'n': '245_n', 'p': '245_p'},
                    multi_volume_fields={'n', 'p'}
                )
                if record_to_save['245_n']:
                    has_volume_number = True
                if record_to_save['245_n'] or record_to_save['245_p']:
                    is_multi_volume = True

            elif field == '100':
                name_match = re.match(r'^(.*?)(?=\$|$)', record[field])
                if name_match:
                    record_to_save[field] = clean_text(name_match.group(1).strip())
                else:
                    record_to_save[field] = field_content

            elif field in ['650', '651']:
                term_match = re.match(r'^(.*?)(?=\$|$)', record[field])
                if term_match:
                    record_to_save[field] = clean_text(term_match.group(1).strip())
                else:
                    record_to_save[field] = field_content

            elif field == '264':
                date_match = re.search(r'\$c\[?(\d{4})\??(?:-\d{4})?\]?|\$c\[?nach (\d{4})\??\]|\$c\[?circa (\d{4})\??\]', record[field])
                if date_match:
                    cleaned_date = next(group for group in date_match.groups() if group)
                    record_to_save[field] = cleaned_date
                else:
                    record_to_save[field] = field_content

            elif field == '041':
                if field_content == 'und' and record['546']:
                    inferred_lang = clean_text(record['546']).lower()
                    if 'german' in inferred_lang:
                        record_to_save[field] = 'ger'
                    elif 'czech' in inferred_lang:
                        record_to_save[field] = 'cze'
                    elif 'polish' in inferred_lang:
                        record_to_save[field] = 'pol'
                else:
                    record_to_save[field] = field_content

            elif field == '490':
                series_a = series_a_pattern.search(record[field])
                series_v = series_v_pattern.search(record[field])
                if series_a:
                    indicator, value = series_a.groups()
                    if not parent_work_id:
                        parent_work_id = clean_text(value)
                        is_multi_volume = True
                if series_v:
                    record_to_save['490_v'] = clean_text(series_v.group(1))
                    is_multi_volume = True
                    has_volume_number = True
                    volume_order, volume_order_notes = parse_volume_order(clean_text(series_v.group(1)))

            elif field == '773':
                subfields = subfield_pattern.findall(record[field])
                process_subfields(
                    field, subfields, record_to_save, record['TTL'],
                    {'q': '773_q', 'w': 'parent_work_id'},
                    multi_volume_fields={'q'}
                )
                if record_to_save['773_q']:
                    has_volume_number = True
                    volume_order, volume_order_notes = parse_volume_order(record_to_save['773_q'])

            elif field == '830':
                subfields = subfield_pattern.findall(record[field])
                process_subfields(
                    field, subfields, record_to_save, record['TTL'],
                    {'a': '830_a'},
                    multi_volume_fields={'a'}
                )
                if record_to_save['830_a'] and not parent_work_id:
                    parent_work_id = record_to_save['830_a']
            record_to_save[field] = field_content
        else:
            record_to_save[field] = None

    if is_multi_volume and not parent_work_id and has_volume_number and record_to_save['245_1']:
        parent_work_id = record_to_save['245_1']

    record_to_save['is_multi_volume'] = is_multi_volume
    record_to_save['volume_order'] = volume_order
    record_to_save['volume_order_notes'] = volume_order_notes
    record_to_save['parent_work_id'] = parent_work_id

    extra_keys = set(record_to_save.keys()) - set(column_order)
    if extra_keys:
        for key in extra_keys:
            del record_to_save[key]

    for key, value in record_to_save.items():
        if value is not None and not isinstance(value, (str, int, bool)):
            record_to_save[key] = str(value)

    records.append(record_to_save)
    record_count += 1

    if len(records) >= chunk_size:
        records = write_csv_chunk(records, output_csv, column_order, first_chunk)
        first_chunk = False

    return first_chunk, records, record_count

# --- SECTION: Main Record Processing ---
# Orchestrates processing of all records from the input file to CSV.
# - Validates input file existence and extracts MARC fields.
# - Reads file, groups lines into records, and processes them in chunks.
# - Handles encoding errors and tracks total records processed.
def process_records(file_path, output_csv, chunk_size=1000):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Input file {file_path} not found")

    marc_fields = extract_marc_fields(file_path)
    if not marc_fields:
        raise ValueError("No valid MARC fields found")

    records = []
    seen_ids = {'TTL': set(), 'PPN': set()}
    defined_fields, column_order = initialize_record(marc_fields)
    first_chunk = True
    record_count = 0

    try:
        with open(file_path, 'r', encoding='utf-8', errors='replace') as file:
            current_record_lines = []
            for line in file:
                line = line.strip()
                if line.startswith('SET:'):
                    if current_record_lines:
                        first_chunk, records, record_count = process_single_record(
                            current_record_lines, marc_fields, defined_fields, column_order,
                            records, chunk_size, output_csv, first_chunk, seen_ids, record_count
                        )
                    current_record_lines = [line]
                else:
                    current_record_lines.append(line)

            if current_record_lines:
                first_chunk, records, record_count = process_single_record(
                    current_record_lines, marc_fields, defined_fields, column_order,
                    records, chunk_size, output_csv, first_chunk, seen_ids, record_count
                )

            if records:
                records = write_csv_chunk(records, output_csv, column_order, first_chunk)

    except UnicodeDecodeError:
        raise

# --- SECTION: Main Execution ---
# Entry point of the script, handling command-line arguments and starting processing.
# - Parses arguments for input file, output CSV, chunk size.
# - Initiates record processing with user-specified options.
def main():
    parser = argparse.ArgumentParser(description="Parse MARC records to CSV")
    parser.add_argument('--input', default='download_WinIBW_vor_1920.txt', help='Input file path')
    parser.add_argument('--output', default='parsed_metadata_full.csv', help='Output CSV path')
    parser.add_argument('--chunk-size', type=int, default=1000, help='Chunk size for CSV writing')
    args = parser.parse_args()
    process_records(args.input, args.output, args.chunk_size)

if __name__ == '__main__':
    main()