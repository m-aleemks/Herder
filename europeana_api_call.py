# Processes a CSV with metadata, queries Europeana API, and uses semantic similarity to match entries.
# Saves results in an updated CSV with minimal progress messages.

# Imports:
# - pandas: Manages CSV data with DataFrames.
# - requests: Sends HTTP requests to Europeana API.
# - argparse: Parses command-line arguments.
# - os: Handles file path operations.
# - re: Uses regular expressions for text cleaning.
# - urllib.parse: Encodes query strings for API requests.
# - json: Stores API results as JSON strings.
# - sentence_transformers: Generates text embeddings for similarity.
# - util (from sentence_transformers): Computes cosine similarity.
# - fuzz (from fuzzywuzzy): Performs fuzzy string matching for authors.
# - string: Provides punctuation for text normalization.
# - unicodedata: Normalizes text encoding.
# - csv: Handles CSV quoting and formatting.
# - logging: Logs minimal progress and error messages.
import pandas as pd
import requests
import argparse
import os
import re
import urllib.parse
import json
from sentence_transformers import SentenceTransformer, util
from fuzzywuzzy import fuzz
import string
import unicodedata
import csv
import logging

# Set up minimal logging for key progress and errors.
logging.basicConfig(level=logging.INFO, format='%(message)s')

# Column renaming for consistency.
RENAME_DICT = {
    "TTL": "title_id",
    "PPN": "PPN_publication_id",
    "245_1": "title_main",
    "245_2": "title_sub",
    "100": "author_main",
    "264": "publication_info",
    "700": "author_additional",
    "041": "language_code",
    "830_a": "series_title",
    "is_multi_volume": "is_multi_volume",
    "volume_order": "volume_order",
    "parent_work_id": "parent_work_id"
}

# Data types for DataFrame columns.
DTYPES = {
    'title_id': 'string',
    'publication_id': 'string',
    'title_main': 'string',
    'title_sub': 'string',
    'author_main': 'string',
    'publication_info': 'string',
    'author_additional': 'string',
    'language_code': 'string',
    'series_title': 'string',
    'is_multi_volume': 'boolean',
    'volume_order': 'string',
    'parent_work_id': 'string',
    'row_id': 'int64',
    'checked': 'boolean',
    'api_total_results': 'Int64',
    'max_similarity_score': 'float64',
    'likely_uploaded': 'boolean'
}

# Configuration:
# - INPUT/OUTPUT_FILE: Names of input/output CSV files.
# - API_KEY: Europeana API key (replace with valid key).
# - START/END_ROW: Row range to process.
# - SIMILARITY_THRESHOLD: Minimum score for a match.
# - MAX_ROWS_PER_REQUEST: Limits API results per request.
# - MAX_QUERY_LENGTH: Caps title length for queries.
INPUT_FILE = "parsed_metadata_full.csv"
OUTPUT_FILE = "europeana_check.csv"
API_KEY = "INSERT_KEY_HERE"
START_ROW = 1
END_ROW = 42
SIMILARITY_THRESHOLD = 0.6
MAX_ROWS_PER_REQUEST = 80
MAX_QUERY_LENGTH = 80

def clean_author(text):
    # Cleans author text, extracts name, removes MARC subfields.
    if pd.isna(text) or text == 'NA':
        return 'NA'
    text = clean_text(text)
    text = re.sub(r'\\{2,}', '', text)
    match = re.search(r'\$a([^$]+)(?=\$|$)', text)
    return match.group(1).strip() if match else re.split(r'\$', text)[0].strip()

def clean_title(text):
    # Cleans and normalizes title text.
    return clean_text(text)

def normalize_text(text):
    # Normalizes text for search by lowercasing and removing punctuation.
    if text == 'NA' or not text:
        return ''
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text.strip()

def extract_year(text):
    # Extracts a four-digit year from publication info.
    if pd.isna(text) or text == 'NA':
        return None
    match = re.search(r'\b(\d{4})\b(?:\?|-|\s*(?:um|circa|ca)\s*\d{4}\?)?|\$c(\d{4})', text)
    return match.group(1) or match.group(2) if match else None

def compute_similarity(local_title, europeana_titles, model):
    # Computes semantic similarity between local and Europeana titles using cosine similarity.
    if not europeana_titles or not local_title:
        return [0.0] * len(europeana_titles)
    embeddings = model.encode([local_title] + europeana_titles, convert_to_tensor=True)
    similarities = util.cos_sim(embeddings[0], embeddings[1:]).flatten()
    return similarities.tolist() if similarities.size else [0.0] * len(europeana_titles)

def compare_authors(local_author, europeana_author):
    # Compares authors using fuzzy matching.
    if local_author == 'NA' or europeana_author == 'NA':
        return 0.0
    return fuzz.ratio(normalize_text(local_author), normalize_text(europeana_author)) / 100.0

def compare_years(local_year, europeana_year):
    # Checks if years are within ±2 years.
    if not local_year or europeana_year == 'NA':
        return 0.0
    try:
        local_year = int(local_year)
        europeana_year = int(europeana_year)
        return 1.0 if abs(local_year - europeana_year) <= 2 else 0.0
    except ValueError:
        return 0.0

def fetch_all_results(query, api_key):
    # Fetches all API results using pagination.
    results = []
    start = 1
    total_results = None
    encoded_query = urllib.parse.quote(query)
    base_url = "https://api.europeana.eu/record/v2/search.json"
    while total_results is None or start <= total_results:
        url = f"{base_url}?query={encoded_query}&wskey={api_key}&rows={MAX_ROWS_PER_REQUEST}&start={start}"
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            data = response.json()
            total_results = data.get('totalResults', 0)
            items = data.get('items', [])
            for item in items:
                result = {
                    'europeana_id': clean_text(item.get('id', 'NA')),
                    'title': clean_text(item.get('title', ['NA'])[0]),
                    'creator': clean_text(item.get('dcCreator', ['NA'])[0]),
                    'year': clean_text(item.get('year', ['NA'])[0]),
                    'url': clean_text(item.get('guid', 'NA'))
                }
                results.append(result)
            start += MAX_ROWS_PER_REQUEST
        else:
            logging.error(f"API request failed with status {response.status_code} at start={start}")
            return results, total_results
    return results, total_results

def clean_text(text):
    # Cleans and normalizes text, handling special characters.
    if pd.isna(text) or text == 'NA' or not text:
        return 'NA'
    text = unicodedata.normalize('NFC', text)
    text = text.replace('\x98', '').replace('\x9c', '').replace('�', '')
    text = re.sub(r'[\x00-\x1F\x7F]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def main():
    # Workflow:
    # 1. Parse command-line arguments for file paths and row range.
    # 2. Validate inputs (API key, input file).
    # 3. Load similarity model.
    # 4. Create/load output CSV.
    # 5. Process rows: query API, compute similarities, update DataFrame.
    # 6. Add dynamic columns and save final CSV.
    parser = argparse.ArgumentParser(description="Check entries against Europeana API")
    parser.add_argument('--input', default=INPUT_FILE, help='Input CSV file')
    parser.add_argument('--output', default=OUTPUT_FILE, help='Output CSV file')
    parser.add_argument('--api_key', default=API_KEY, help='Europeana API key')
    parser.add_argument('--start', type=int, default=START_ROW, help='Start row')
    parser.add_argument('--end', type=int, default=END_ROW, help='End row')
    parser.add_argument('--top_n', type=int, default=20, help='Number of top results')
    args = parser.parse_args()

    # Validate inputs
    if not args.api_key:
        logging.error("Invalid or missing API key.")
        return
    if not os.path.exists(args.input):
        logging.error(f"Input file {args.input} does not exist")
        return

    logging.info("Loading similarity model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')

    # Create/load output CSV
    if not os.path.exists(args.output):
        logging.info(f"Creating output CSV {args.output}...")
        df = pd.read_csv(args.input, encoding='utf-8')
        columns_to_keep = list(RENAME_DICT.keys())
        df = df[columns_to_keep].rename(columns=RENAME_DICT)
        df['author_main'] = df['author_main'].apply(clean_author)
        df['author_additional'] = df['author_additional'].apply(clean_author)
        df['title_main'] = df['title_main'].apply(clean_title)
        df['title_sub'] = df['title_sub'].apply(clean_title)
        df['row_id'] = df.index + 1
        df['checked'] = False
        df['api_total_results'] = pd.Series(dtype='Int64')
        df['max_similarity_score'] = pd.Series(dtype='float64')
        df['likely_uploaded'] = pd.Series(dtype='boolean')
        df = df.astype({k: v for k, v in DTYPES.items() if k in df.columns})
        df.to_csv(args.output, index=False, na_rep='NA', quoting=csv.QUOTE_ALL, escapechar='\\', lineterminator='\n', encoding='utf-8')
    else:
        logging.info(f"Loading existing output CSV {args.output}...")
        df = pd.read_csv(args.output, encoding='utf-8', na_values=['NA'], dtype=DTYPES, low_memory=False)
        df['author_main'] = df['author_main'].apply(clean_author)
        df['author_additional'] = df['author_additional'].apply(clean_author)
        df['title_main'] = df['title_main'].apply(clean_title)
        df['title_sub'] = df['title_sub'].apply(clean_title)
        df['api_total_results'] = pd.to_numeric(df['api_total_results'], errors='coerce').astype('Int64')
        df['max_similarity_score'] = pd.to_numeric(df['max_similarity_score'], errors='coerce').astype('float64')
        df['likely_uploaded'] = df['likely_uploaded'].astype('boolean')

    # Filter rows to process
    rows_to_process = df[
        (df['row_id'] >= args.start) &
        (df['row_id'] <= args.end) &
        (~df['checked']) &
        (df['title_main'].notna() & (df['title_main'] != 'NA')) &
        (~df['volume_order'].notna() | df['volume_order'].str.match(r'^\d*\.?\d*$|^[A-Za-z]$|^Erg\.-Bd$'))
    ]
    logging.info(f"Processing {len(rows_to_process)} rows from {args.start} to {args.end}...")

    # Handle invalid rows
    invalid_rows = df[
        (df['row_id'] >= args.start) &
        (df['row_id'] <= args.end) &
        (~df['checked']) &
        ((df['title_main'].isna() | (df['title_main'] == 'NA')) |
         (df['volume_order'].notna() & ~df['volume_order'].str.match(r'^\d*\.?\d*$|^[A-Za-z]$|^Erg\.-Bd$')))
    ]
    if not invalid_rows.empty:
        logging.info(f"Skipping {len(invalid_rows)} invalid rows (missing title or invalid volume_order)")
        for index, _ in invalid_rows.iterrows():
            df.at[index, 'checked'] = True
            df.at[index, 'api_total_results'] = pd.NA
            df.at[index, 'max_similarity_score'] = pd.NA
            df.at[index, 'likely_uploaded'] = pd.NA

    row_results = {}
    for index, row in rows_to_process.iterrows():
        logging.info(f"Processing row {row['row_id']}...")
        # Construct query
        title_parts = [row['title_main']] if pd.notna(row['title_main']) and row['title_main'] != 'NA' else []
        if pd.notna(row['title_sub']) and row['title_sub'] != 'NA':
            title_parts.append(row['title_sub'])
        title = " ".join(title_parts).strip()
        local_title = title
        local_author = row['author_main'] if row['author_main'] != 'NA' else row['author_additional']
        local_year = extract_year(row['publication_info'])

        normalized_title = normalize_text(title)[:MAX_QUERY_LENGTH]
        if not normalized_title:
            logging.info(f"Row {row['row_id']}: No valid title for query")
            df.at[index, 'checked'] = True
            df.at[index, 'api_total_results'] = 0
            df.at[index, 'max_similarity_score'] = 0.0
            df.at[index, 'likely_uploaded'] = False
            continue

        query_parts = [f'"{normalized_title}"']
        if local_author and local_author != 'NA':
            query_parts.append(f'who:{normalize_text(local_author)}')
        if local_year:
            query_parts.append(f'timestamp_created:[{local_year} TO {int(local_year)+2}]')
        query = ' '.join(query_parts)

        # Fetch and process API results
        results, total_results = fetch_all_results(query, args.api_key)
        if total_results is None:
            logging.error(f"Row {row['row_id']}: Failed to retrieve API results")
            df.at[index, 'checked'] = True
            df.at[index, 'api_total_results'] = pd.NA
            df.at[index, 'max_similarity_score'] = pd.NA
            df.at[index, 'likely_uploaded'] = pd.NA
            row_results[row['row_id']] = {
                'total_results': pd.NA,
                'results': [],
                'similarities': [],
                'max_similarity': pd.NA,
                'likely_uploaded': pd.NA
            }
            continue

        if total_results == 0:
            similarities = []
            top_results = []
            top_similarities = []
        else:
            europeana_titles = [item.get('title', 'NA') for item in results]
            similarities = compute_similarity(local_title, europeana_titles, model)
            author_scores = [compare_authors(local_author, item.get('creator', 'NA')) for item in results]
            year_scores = [compare_years(local_year, item.get('year', 'NA')) for item in results]
            combined_scores = [0.6 * sim + 0.2 * auth + 0.2 * yr for sim, auth, yr in zip(similarities, author_scores, year_scores)]
            paired = list(zip(results, combined_scores))
            paired_sorted = sorted(paired, key=lambda x: x[1], reverse=True)
            top_n = paired_sorted[:args.top_n]
            top_results = [p[0] for p in top_n]
            top_similarities = [p[1] for p in top_n]

        max_similarity = max(top_similarities) if top_similarities else 0.0
        likely_uploaded = max_similarity > SIMILARITY_THRESHOLD
        logging.info(f"Row {row['row_id']}: Found {total_results} results, max similarity {max_similarity:.3f}, likely uploaded: {likely_uploaded}")

        row_results[row['row_id']] = {
            'total_results': total_results,
            'results': top_results,
            'similarities': top_similarities,
            'max_similarity': max_similarity,
            'likely_uploaded': likely_uploaded
        }

        df.at[index, 'api_total_results'] = total_results
        df.at[index, 'max_similarity_score'] = max_similarity
        df.at[index, 'likely_uploaded'] = likely_uploaded
        df.at[index, 'checked'] = True

        # Save progress
        df.to_csv(args.output, index=False, na_rep='NA', quoting=csv.QUOTE_ALL, escapechar='\\', lineterminator='\n', encoding='utf-8')
        logging.info(f"Saved progress for row {row['row_id']}")

    # Add dynamic columns for top results
    dynamic_columns = []
    for i in range(1, args.top_n + 1):
        dynamic_columns.append(f'api_result_{i}')
        dynamic_columns.append(f'api_result_{i}_similarity')
    for col in dynamic_columns:
        if col not in df.columns:
            df[col] = pd.Series(dtype='string' if 'similarity' not in col else 'float64')

    for index, row in df.iterrows():
        row_id = row['row_id']
        if row_id in row_results:
            results = row_results[row_id]['results']
            similarities = row_results[row_id]['similarities']
            for i in range(args.top_n):
                col_result = f'api_result_{i+1}'
                col_sim = f'api_result_{i+1}_similarity'
                if i < len(results):
                    df.at[index, col_result] = json.dumps(results[i])
                    df.at[index, col_sim] = similarities[i]
                else:
                    df.at[index, col_result] = 'NA'
                    df.at[index, col_sim] = pd.NA

    # Order and save final CSV
    static_cols = [col for col in df.columns if not col.startswith('api_result_')]
    dynamic_cols = [col for col in df.columns if col.startswith('api_result_')]
    df[static_cols + dynamic_cols].to_csv(args.output, index=False, na_rep='NA', quoting=csv.QUOTE_ALL, escapechar='\\', lineterminator='\n', encoding='utf-8')
    logging.info(f"Completed processing. Saved {args.output}")

if __name__ == "__main__":
    main()  # Runs CSV processing, API queries, similarity checks, and result saving.