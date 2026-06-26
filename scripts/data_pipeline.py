"""
TG EAPCET (formerly TS EAMCET) Data Acquisition and Normalization Pipeline.
Author: Senior AI Architect
Description:
    Processes raw EAPCET cutoff ranking datasets for years 2021 to 2025.
    Downloads missing official documents, parses text-based PDFs (2022, 2023, 2025)
    and Scribd JSONP page chunks (2024), standardizes categories, merges them with 
    historical 2021 local data, applies strict validation guardrails, and outputs 
    a clean unified master CSV.
"""

import os
import re
import csv
import json
import gzip
import urllib.request
import pypdf
from html.parser import HTMLParser

class ScribdHTMLParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack = []
        self.current_coord = (None, None)
        self.text_blocks = []
        
    def handle_starttag(self, tag, attrs):
        attrs_dict = dict(attrs)
        style = attrs_dict.get('style', '')
        
        left = None
        top = None
        if style:
            left_match = re.search(r'left:\s*(\d+)px', style)
            top_match = re.search(r'top:\s*(\d+)px', style)
            if left_match:
                left = int(left_match.group(1))
            if top_match:
                top = int(top_match.group(1))
                
        parent_left, parent_top = self.current_coord
        new_left = left if left is not None else parent_left
        new_top = top if top is not None else parent_top
        
        self.current_coord = (new_left, new_top)
        self.stack.append(self.current_coord)
        
    def handle_endtag(self, tag):
        if self.stack:
            self.stack.pop()
        if self.stack:
            self.current_coord = self.stack[-1]
        else:
            self.current_coord = (None, None)
            
    def handle_data(self, data):
        left, top = self.current_coord
        if left is not None and top is not None:
            self.text_blocks.append({
                'left': left,
                'top': top,
                'text': data
            })

class EAPCETDataPipeline:
    def __init__(self):
        self.workspace_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.raw_dir = os.path.join(self.workspace_dir, "data", "raw")
        self.processed_dir = os.path.join(self.workspace_dir, "data", "processed")
        
        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        
        self.master_csv_path = os.path.join(self.processed_dir, "eapcet_cutoffs_master.csv")
        
        # Mappings for 22 categories (2025)
        self.categories_map_25 = [
            ("OC", "M"), ("OC", "F"),
            ("BC_A", "M"), ("BC_A", "F"),
            ("BC_B", "M"), ("BC_B", "F"),
            ("BC_C", "M"), ("BC_C", "F"),
            ("BC_D", "M"), ("BC_D", "F"),
            ("BC_E", "M"), ("BC_E", "F"),
            ("SC_I", "M"), ("SC_I", "F"),
            ("SC_II", "M"), ("SC_II", "F"),
            ("SC_III", "M"), ("SC_III", "F"),
            ("ST", "M"), ("ST", "F"),
            ("EWS", "M"), ("EWS", "F")
        ]
        
        # Mappings for 18 categories (2022, 2023, 2024)
        self.categories_map_18 = [
            ("OC", "M"), ("OC", "F"),
            ("BC_A", "M"), ("BC_A", "F"),
            ("BC_B", "M"), ("BC_B", "F"),
            ("BC_C", "M"), ("BC_C", "F"),
            ("BC_D", "M"), ("BC_D", "F"),
            ("BC_E", "M"), ("BC_E", "F"),
            ("SC", "M"), ("SC", "F"),
            ("ST", "M"), ("ST", "F"),
            ("EWS", "M"), ("EWS", "F")
        ]
        
        # Excluded streams (Pharmacy, Pharm.D, etc.)
        self.pharmacy_keywords = {"PHM", "PHD", "PDB", "PHARMACY", "PHARM", "PHE", "PHD"}
        
        # In-memory dictionaries to map codes to names across years
        self.college_map = {} # college_code -> {name, place, district, coed, type}
        self.branch_map = {}  # branch_code -> branch_name
        
        self.initialize_name_mappings()

    def initialize_name_mappings(self):
        """Pre-populates dictionaries with common college and branch names to repair missing strings."""
        self.branch_map.update({
            "CSE": "COMPUTER SCIENCE AND ENGINEERING",
            "CSM": "COMPUTER SCIENCE AND ENGINEERING (ARTIFICIAL INTELLIGENCE AND MACHINE LEARNING)",
            "CSD": "COMPUTER SCIENCE AND ENGINEERING (DATA SCIENCE)",
            "CSN": "COMPUTER SCIENCE AND ENGINEERING (NETWORKS)",
            "CSO": "COMPUTER SCIENCE AND ENGINEERING (IOT)",
            "CSG": "COMPUTER SCIENCE AND ENGINEERING (CYBER SECURITY)",
            "CSW": "COMPUTER SCIENCE AND ENGINEERING (IOT AND CYBER SECURITY INCLUDING BLOCK CHAIN TECHNOLOGY)",
            "CSB": "COMPUTER SCIENCE AND BUSINESS SYSTEM",
            "CSS": "COMPUTER SCIENCE AND SYSTEMS ENGINEERING",
            "ECE": "ELECTRONICS AND COMMUNICATION ENGINEERING",
            "EEE": "ELECTRICAL AND ELECTRONICS ENGINEERING",
            "INF": "INFORMATION TECHNOLOGY",
            "MEC": "MECHANICAL ENGINEERING",
            "CIV": "CIVIL ENGINEERING",
            "AID": "ARTIFICIAL INTELLIGENCE AND DATA SCIENCE",
            "AIM": "ARTIFICIAL INTELLIGENCE AND MACHINE LEARNING",
            "CIC": "CSE (IOT AND CYBER SECURITY INCLUDING BLOCK CHAIN TECHNOLOGY)",
            "BIO": "BIO-TECHNOLOGY",
            "CHE": "CHEMICAL ENGINEERING",
            "AGR": "AGRICULTURAL ENGINEERING",
            "DRG": "DAIRY TECHNOLOGY",
            "FDT": "FOOD TECHNOLOGY",
            "MIN": "MINING ENGINEERING",
            "MET": "METALLURGICAL ENGINEERING",
            "TXT": "TEXTILE TECHNOLOGY",
            "BME": "BIO-MEDICAL ENGINEERING",
            "CST": "COMPUTER SCIENCE AND TECHNOLOGY"
        })

    def build_global_lookup_from_pdfs(self):
        """Builds lookup tables of college code -> name/details by scanning searchable PDFs (2022, 2025)."""
        print("Building global lookups of college codes from 2022 and 2025 PDFs...")
        
        # 1. Scan 2025 PDF
        pdf_2025 = os.path.join(self.raw_dir, "TGEAPCET_2025_FINALPHASE_LASTRANKS.pdf")
        if os.path.exists(pdf_2025):
            try:
                reader = pypdf.PdfReader(pdf_2025)
                ranks_regex = re.compile(r'((?:(?:\d+|NA)\s+){21}(?:\d+|NA))\s+([A-Z]+)$')
                for page in reader.pages:
                    lines = page.extract_text().split("\n")[53:] # Skip header
                    for line in lines:
                        match = ranks_regex.search(line.strip())
                        if match:
                            detail_str = line.strip()[:match.start()].strip()
                            words = detail_str.split()
                            coed_idx = -1
                            for idx, w in enumerate(words):
                                if w in ("COED", "GIRLS"):
                                    coed_idx = idx
                                    break
                            if coed_idx != -1 and coed_idx >= 3:
                                college_code = words[0]
                                place = words[coed_idx - 2]
                                dist_code = words[coed_idx - 1]
                                coed = words[coed_idx]
                                col_type = words[coed_idx + 1]
                                college_name = " ".join(words[1:coed_idx - 2])
                                branch_code = words[coed_idx + 2]
                                branch_name = " ".join(words[coed_idx + 3:])
                                
                                if college_code not in self.college_map:
                                    self.college_map[college_code] = {
                                        "name": college_name,
                                        "place": place,
                                        "district": dist_code,
                                        "coed": coed,
                                        "type": col_type
                                    }
                                if branch_code not in self.branch_map and branch_name:
                                    self.branch_map[branch_code] = branch_name
            except Exception as e:
                print(f"  Warning: failed to scan 2025 for lookups: {e}")

        # 2. Scan 2022 PDF
        pdf_2022 = os.path.join(self.raw_dir, "2022_final.pdf")
        if os.path.exists(pdf_2022):
            try:
                reader = pypdf.PdfReader(pdf_2022)
                ranks_regex_22 = re.compile(r'((?:(?:\d+|NA)\s+){18}(?:\d+|NA))\s+([A-Z]+)$')
                for page in reader.pages:
                    lines = page.extract_text().split("\n")[33:] # Skip header
                    for line in lines:
                        match = ranks_regex_22.search(line.strip())
                        if match:
                            detail_str = line.strip()[:match.start()].strip()
                            words = detail_str.split()
                            coed_idx = -1
                            for idx, w in enumerate(words):
                                if w in ("COED", "GIRLS"):
                                    coed_idx = idx
                                    break
                            if coed_idx != -1 and coed_idx >= 3:
                                college_code = words[0]
                                place = words[coed_idx - 2]
                                dist_code = words[coed_idx - 1]
                                coed = words[coed_idx]
                                col_type = words[coed_idx + 1]
                                college_name = " ".join(words[1:coed_idx - 2])
                                branch_code = words[coed_idx + 3] # Skip year of estb
                                branch_name = " ".join(words[coed_idx + 4:])
                                
                                if college_code not in self.college_map:
                                    self.college_map[college_code] = {
                                        "name": college_name,
                                        "place": place,
                                        "district": dist_code,
                                        "coed": coed,
                                        "type": col_type
                                    }
                                if branch_code not in self.branch_map and branch_name:
                                    self.branch_map[branch_code] = branch_name
            except Exception as e:
                print(f"  Warning: failed to scan 2022 for lookups: {e}")

        print(f"Lookups built: {len(self.college_map)} colleges, {len(self.branch_map)} branches.")

    def parse_2025_pdf(self):
        """Parses the 2025 PDF including NA cutoffs."""
        print("Parsing 2025 PDF...")
        pdf_path = os.path.join(self.raw_dir, "TGEAPCET_2025_FINALPHASE_LASTRANKS.pdf")
        if not os.path.exists(pdf_path):
            print("  2025 PDF not found.")
            return []
            
        reader = pypdf.PdfReader(pdf_path)
        # 22 ranks followed by affiliation
        ranks_regex = re.compile(r'((?:(?:\d+|NA)\s+){21}(?:\d+|NA))\s+([A-Z]+)$')
        
        records = []
        current_record = []
        
        for page in reader.pages:
            lines = page.extract_text().split("\n")[53:] # Skip header
            for line in lines:
                line = line.strip()
                if not line or "LAST RANK STATEMENT" in line or (line.endswith("of 33") and len(line) < 15):
                    continue
                    
                current_record.append(line)
                match = ranks_regex.search(line)
                if match:
                    full_text = " ".join(current_record)
                    match_full = ranks_regex.search(full_text)
                    if not match_full:
                        current_record = []
                        continue
                        
                    ranks_str = match_full.group(1)
                    affiliation = match_full.group(2)
                    detail_str = full_text[:match_full.start()].strip()
                    
                    ranks_tokens = ranks_str.split()
                    words = detail_str.split()
                    
                    coed_idx = -1
                    for idx, word in enumerate(words):
                        if word in ("COED", "GIRLS"):
                            coed_idx = idx
                            break
                            
                    if coed_idx == -1:
                        current_record = []
                        continue
                        
                    try:
                        college_code = words[0]
                        dist_code = words[coed_idx - 1]
                        place = words[coed_idx - 2]
                        college_name = " ".join(words[1:coed_idx - 2])
                        coed = words[coed_idx]
                        college_type = words[coed_idx + 1]
                        branch_code = words[coed_idx + 2]
                        branch_name = " ".join(words[coed_idx + 3:])
                        
                        if branch_code.upper() in self.pharmacy_keywords or "PHARM" in branch_name.upper():
                            current_record = []
                            continue
                            
                        for cat_idx, rank_str in enumerate(ranks_tokens):
                            if rank_str == "NA":
                                continue
                            rank = int(rank_str)
                            caste, gender = self.categories_map_25[cat_idx]
                            records.append({
                                "year": 2025,
                                "college_code": college_code,
                                "college_name": college_name,
                                "place": place,
                                "district": dist_code,
                                "coed": coed,
                                "college_type": college_type,
                                "branch_code": branch_code,
                                "branch_name": branch_name,
                                "category": caste,
                                "gender": gender,
                                "cutoff_rank": rank,
                                "affiliation": affiliation
                            })
                    except Exception:
                        pass
                    current_record = []
        print(f"-> Extracted {len(records)} 2025 records.")
        return records

    def parse_2022_pdf(self):
        """Parses the 2022 PDF."""
        print("Parsing 2022 PDF...")
        pdf_path = os.path.join(self.raw_dir, "2022_final.pdf")
        if not os.path.exists(pdf_path):
            print("  2022 PDF not found.")
            return []
            
        reader = pypdf.PdfReader(pdf_path)
        # 18 ranks + 1 tuition fee = 19 tokens followed by affiliation
        ranks_regex = re.compile(r'((?:(?:\d+|NA)\s+){18}(?:\d+|NA))\s+([A-Z]+)$')
        
        records = []
        current_record = []
        
        for page in reader.pages:
            lines = page.extract_text().split("\n")[33:] # Skip header
            for line in lines:
                line = line.strip()
                if not line or "LAST RANK STATEMENT" in line or (line.endswith("of 30") and len(line) < 15):
                    continue
                    
                current_record.append(line)
                match = ranks_regex.search(line)
                if match:
                    full_text = " ".join(current_record)
                    match_full = ranks_regex.search(full_text)
                    if not match_full:
                        current_record = []
                        continue
                        
                    ranks_str = match_full.group(1)
                    affiliation = match_full.group(2)
                    detail_str = full_text[:match_full.start()].strip()
                    
                    tokens = ranks_str.split()
                    ranks_tokens = tokens[:18] # First 18 are ranks
                    
                    words = detail_str.split()
                    coed_idx = -1
                    for idx, word in enumerate(words):
                        if word in ("COED", "GIRLS"):
                            coed_idx = idx
                            break
                            
                    if coed_idx == -1:
                        current_record = []
                        continue
                        
                    try:
                        college_code = words[0]
                        dist_code = words[coed_idx - 1]
                        place = words[coed_idx - 2]
                        college_name = " ".join(words[1:coed_idx - 2])
                        coed = words[coed_idx]
                        college_type = words[coed_idx + 1]
                        branch_code = words[coed_idx + 3] # Skip Year of Estb
                        branch_name = " ".join(words[coed_idx + 4:])
                        
                        if branch_code.upper() in self.pharmacy_keywords or "PHARM" in branch_name.upper():
                            current_record = []
                            continue
                            
                        for cat_idx, rank_str in enumerate(ranks_tokens):
                            if rank_str == "NA":
                                continue
                            rank = int(rank_str)
                            caste, gender = self.categories_map_18[cat_idx]
                            
                            records.append({
                                "year": 2022,
                                "college_code": college_code,
                                "college_name": college_name,
                                "place": place,
                                "district": dist_code,
                                "coed": coed,
                                "college_type": college_type,
                                "branch_code": branch_code,
                                "branch_name": branch_name,
                                "category": caste,
                                "gender": gender,
                                "cutoff_rank": rank,
                                "affiliation": affiliation
                            })
                    except Exception:
                        pass
                    current_record = []
        print(f"-> Extracted {len(records)} 2022 records.")
        return records

    def parse_2023_pdf(self):
        """Parses the 2023 PDF. The PDF has concatenated OCR text, so we extract
        all text, then use regex finditer to locate each rank sequence and parse
        the metadata prefix before each match.
        Format: <college_code> <district> COED|GIRLS PVT|GOV|UNIV|SF <year_of_estb> <branch_code> [branch_name] <18 ranks> <tuition_fee> <affiliation>
        """
        print("Parsing 2023 PDF...")
        pdf_path = os.path.join(self.raw_dir, "2023_final.pdf")
        if not os.path.exists(pdf_path):
            print("  2023 PDF not found.")
            return []

        reader = pypdf.PdfReader(pdf_path)

        # Concatenate all text from all pages
        all_text = ""
        for page in reader.pages:
            all_text += page.extract_text() + "\n"

        # Pattern to match 18 rank values + tuition fee + affiliation
        rank_pattern = re.compile(
            r'((?:(?:\d+|NA)\s+){17}(?:\d+|NA))\s+(\d+)\s+(JNTUH|OU|PJTSAU|KU|AU|PVNRTVU)'
        )
        # Pattern to extract metadata from prefix text before ranks
        meta_pattern = re.compile(
            r'(COED|GIRLS)\s*(PVT|GOV|UNIV|SF)\s+(\d{4})\s+([A-Z]{2,4})\s*(.*?)$'
        )

        matches_iter = list(rank_pattern.finditer(all_text))
        records = []
        prev_end = 0

        for m in matches_iter:
            prefix = all_text[prev_end:m.start()].strip()
            prefix = prefix.replace("\n", " ").replace("\t", " ")
            prefix = re.sub(r'\s+', ' ', prefix).strip()
            prev_end = m.end()

            ranks_str = m.group(1)
            affiliation = m.group(3)

            fm = meta_pattern.search(prefix)
            if not fm:
                continue

            try:
                coed = fm.group(1)
                college_type = fm.group(2)
                branch_code = fm.group(4).upper()

                # Extract college code and district from text before COED/GIRLS
                before_coed = prefix[:fm.start()].strip()
                words_before = before_coed.split()
                if not words_before:
                    continue

                # College code is the first word; district is the last word
                college_code = words_before[0]
                district = words_before[-1] if len(words_before) > 1 else "UNKNOWN"

                # Look up college metadata from global maps
                col_meta = self.college_map.get(college_code, {
                    "name": college_code, "place": "UNKNOWN",
                    "district": district, "coed": coed, "type": college_type
                })

                branch_name = self.branch_map.get(branch_code, branch_code)

                if branch_code.upper() in self.pharmacy_keywords or "PHARM" in branch_name.upper():
                    continue

                ranks_tokens = ranks_str.split()[:18]
                for cat_idx, rank_str in enumerate(ranks_tokens):
                    if rank_str == "NA":
                        continue
                    rank = int(rank_str)
                    caste, gender = self.categories_map_18[cat_idx]

                    records.append({
                        "year": 2023,
                        "college_code": college_code,
                        "college_name": col_meta["name"],
                        "place": col_meta["place"],
                        "district": col_meta.get("district", district),
                        "coed": coed,
                        "college_type": college_type,
                        "branch_code": branch_code,
                        "branch_name": branch_name,
                        "category": caste,
                        "gender": gender,
                        "cutoff_rank": rank,
                        "affiliation": affiliation
                    })
            except Exception:
                pass

        print(f"-> Extracted {len(records)} 2023 records.")
        return records

    def parse_2024_chunks(self):
        """Parses the 2024 Scribd JSONP page chunks using coordinate-based HTMLParser."""
        print("Parsing 2024 JSONP chunks...")
        chunks_dir = os.path.join(self.raw_dir, "2024_chunks")
        if not os.path.exists(chunks_dir):
            print("  2024 chunks directory not found.")
            return []
            
        records = []
        
        for file in sorted(os.listdir(chunks_dir), key=lambda x: int(re.search(r'\d+', x).group()) if re.search(r'\d+', x) else 0):
            if not file.endswith(".jsonp"):
                continue
                
            jsonp_path = os.path.join(chunks_dir, file)
            try:
                with open(jsonp_path, 'rb') as f:
                    raw_data = f.read()
                if raw_data.startswith(b'\x1f\x8b'):
                    data = gzip.decompress(raw_data)
                else:
                    data = raw_data
                    
                text = data.decode('utf-8', errors='ignore')
                start = text.find('([') + 1
                end = text.rfind('])') + 1
                json_str = text[start:end]
                page_data = json.loads(json_str)
                html_content = page_data[0]
                
                parser = ScribdHTMLParser()
                parser.feed(html_content)
                
                # Group by top coordinate (2px tolerance)
                rows = {}
                for block in parser.text_blocks:
                    top = block['top']
                    found_row_top = None
                    for r_top in rows.keys():
                        if abs(r_top - top) <= 2:
                            found_row_top = r_top
                            break
                    if found_row_top is not None:
                        rows[found_row_top].append(block)
                    else:
                        rows[top] = [block]
                        
                for top in sorted(rows.keys()):
                    sorted_blocks = sorted(rows[top], key=lambda x: x['left'])
                    merged_spans = []
                    for b in sorted_blocks:
                        if not merged_spans:
                            merged_spans.append(dict(b))
                        else:
                            prev = merged_spans[-1]
                            if abs(b['left'] - prev['left']) <= 2:
                                prev['text'] += b['text']
                            elif b['left'] > prev['left'] and (b['left'] - prev['left']) <= len(prev['text']) * 12 + 10:
                                prev['text'] += b['text']
                            else:
                                merged_spans.append(dict(b))
                                
                    # Filter out empty spans and strip text
                    merged_spans = [s for s in merged_spans if s['text'].strip()]
                    
                    # Columns in 2024:
                    # Spans with left < 1100: College Code, College Name, Place (concat)
                    # Spans with 1100 <= left < 1300: Branch Code
                    # Spans with left >= 1300: Ranks (18 ranks + tuition fee + affiliation)
                    col_details = []
                    col_branch = []
                    col_ranks = []
                    
                    for s in merged_spans:
                        left = s['left']
                        text_val = s['text'].strip()
                        if left < 1100:
                            col_details.append(text_val)
                        elif left < 1300:
                            col_branch.append(text_val)
                        else:
                            col_ranks.append(text_val)
                            
                    details_str = " ".join(col_details)
                    branch_code = " ".join(col_branch).upper()
                    ranks_str = " ".join(col_ranks)
                    
                    if not details_str or not branch_code or not ranks_str:
                        continue
                        
                    # Skip headers
                    if "Inst" in details_str or "Institute" in details_str or "Branch" in branch_code:
                        continue
                        
                    # Extract college code (first word)
                    words = details_str.split()
                    college_code = words[0]
                    col_meta = self.college_map.get(college_code, {
                        "name": " ".join(words[1:-1]) if len(words) > 2 else college_code,
                        "place": words[-1] if len(words) > 1 else "UNKNOWN",
                        "district": "UNKNOWN",
                        "coed": "COED",
                        "type": "PVT"
                    })
                    
                    # Parse ranks
                    rank_tokens = ranks_str.split()
                    if len(rank_tokens) < 18:
                        continue
                        
                    ranks_18 = rank_tokens[:18]
                    # The last word after the 18 ranks + tuition fee should be affiliation
                    affiliation = rank_tokens[-1] if len(rank_tokens) >= 20 else "UNKNOWN"
                    
                    branch_name = self.branch_map.get(branch_code, branch_code)
                    
                    if branch_code in self.pharmacy_keywords or "PHARM" in branch_name.upper():
                        continue
                        
                    for cat_idx, rank_str in enumerate(ranks_18):
                        if rank_str == "NA":
                            continue
                        try:
                            rank = int(rank_str)
                            caste, gender = self.categories_map_18[cat_idx]
                            
                            records.append({
                                "year": 2024,
                                "college_code": college_code,
                                "college_name": col_meta["name"],
                                "place": col_meta["place"],
                                "district": col_meta["district"],
                                "coed": col_meta["coed"],
                                "college_type": col_meta["type"],
                                "branch_code": branch_code,
                                "branch_name": branch_name,
                                "category": caste,
                                "gender": gender,
                                "cutoff_rank": rank,
                                "affiliation": affiliation
                            })
                        except ValueError:
                            pass
            except Exception as e:
                print(f"  Warning: failed to parse {file}: {e}")
                
        print(f"-> Extracted {len(records)} 2024 records.")
        return records

    def parse_2025_first_phase_pdf(self):
        """Parses the 2025 First Phase PDF. Same format as final phase (22 rank columns)."""
        print("Parsing 2025 First Phase PDF...")
        pdf_path = os.path.join(self.raw_dir, "TGEAPCET_2025_LASTRANKS_FirstPhase.pdf")
        if not os.path.exists(pdf_path):
            print("  2025 First Phase PDF not found.")
            return []

        reader = pypdf.PdfReader(pdf_path)
        # 22 ranks followed by affiliation (same as final phase)
        ranks_regex = re.compile(r'((?:(?:\d+|NA)\s+){21}(?:\d+|NA))\s+([A-Z]+)$')

        records = []
        current_record = []

        for page in reader.pages:
            lines = page.extract_text().split("\n")[53:]  # Skip header (same as final)
            for line in lines:
                line = line.strip()
                if not line or "LAST RANK STATEMENT" in line or ("First Phase" in line and len(line) < 30):
                    continue

                current_record.append(line)
                match = ranks_regex.search(line)
                if match:
                    full_text = " ".join(current_record)
                    match_full = ranks_regex.search(full_text)
                    if not match_full:
                        current_record = []
                        continue

                    ranks_str = match_full.group(1)
                    affiliation = match_full.group(2)
                    detail_str = full_text[:match_full.start()].strip()

                    ranks_tokens = ranks_str.split()
                    words = detail_str.split()

                    coed_idx = -1
                    for idx, word in enumerate(words):
                        if word in ("COED", "GIRLS"):
                            coed_idx = idx
                            break

                    if coed_idx == -1:
                        current_record = []
                        continue

                    try:
                        college_code = words[0]
                        dist_code = words[coed_idx - 1]
                        place = words[coed_idx - 2]
                        college_name = " ".join(words[1:coed_idx - 2])
                        coed = words[coed_idx]
                        college_type = words[coed_idx + 1]
                        branch_code = words[coed_idx + 2]
                        branch_name = " ".join(words[coed_idx + 3:])

                        if branch_code.upper() in self.pharmacy_keywords or "PHARM" in branch_name.upper():
                            current_record = []
                            continue

                        for cat_idx, rank_str in enumerate(ranks_tokens):
                            if rank_str == "NA":
                                continue
                            rank = int(rank_str)
                            caste, gender = self.categories_map_25[cat_idx]
                            records.append({
                                "year": 2025,
                                "college_code": college_code,
                                "college_name": college_name,
                                "place": place,
                                "district": dist_code,
                                "coed": coed,
                                "college_type": college_type,
                                "branch_code": branch_code,
                                "branch_name": branch_name,
                                "category": caste,
                                "gender": gender,
                                "cutoff_rank": rank,
                                "affiliation": affiliation,
                                "_phase": "first"
                            })
                    except Exception:
                        pass
                    current_record = []
        print(f"-> Extracted {len(records)} 2025 First Phase records.")
        return records

    def normalize_metadata(self, all_records):
        """Normalizes college and branch metadata across all years.
        Builds a canonical lookup from the most authoritative year (2025 final -> 2024 -> 2022 -> 2021)
        and applies it to ALL records so every row for a given college_code has identical metadata.
        Also cleans branch_name newlines.
        """
        print("Normalizing metadata across years...")

        # 1. Build canonical college lookup: prefer 2025 final > 2024 > 2022 > 2021
        canonical_college = {}  # college_code -> {name, place, district, coed, type}
        canonical_branch = dict(self.branch_map)  # Start with pre-populated branch_map

        # Sort records by year descending so 2025 data overwrites older data
        year_priority = {2025: 0, 2024: 1, 2023: 2, 2022: 3, 2021: 4}
        sorted_records = sorted(all_records, key=lambda r: year_priority.get(r["year"], 99))

        for r in sorted_records:
            cc = r["college_code"]
            # Skip records with phase=first for canonical building - prefer final phase
            if r.get("_phase") == "first":
                # Only use first phase if no canonical entry exists yet
                if cc not in canonical_college:
                    canonical_college[cc] = {
                        "name": r["college_name"],
                        "place": r["place"],
                        "district": r["district"],
                        "coed": r["coed"],
                        "type": r["college_type"]
                    }
                continue

            if cc not in canonical_college:
                canonical_college[cc] = {
                    "name": r["college_name"],
                    "place": r["place"],
                    "district": r["district"],
                    "coed": r["coed"],
                    "type": r["college_type"]
                }

            bc = r["branch_code"]
            bn = r["branch_name"]
            if bc not in canonical_branch and bn and bn != bc:
                canonical_branch[bc] = bn

        print(f"  Canonical colleges: {len(canonical_college)}, branches: {len(canonical_branch)}")

        # 2. Apply canonical metadata to ALL records
        for r in all_records:
            cc = r["college_code"]
            if cc in canonical_college:
                meta = canonical_college[cc]
                r["college_name"] = meta["name"]
                r["place"] = meta["place"]
                r["district"] = meta["district"]
                r["coed"] = meta["coed"]
                r["college_type"] = meta["type"]

            bc = r["branch_code"]
            if bc in canonical_branch:
                r["branch_name"] = canonical_branch[bc]

            # Clean newlines from branch_name
            if r["branch_name"]:
                r["branch_name"] = r["branch_name"].replace("\n", " ").replace("\r", " ")
                r["branch_name"] = re.sub(r'\s+', ' ', r["branch_name"]).strip()

        return all_records

    def consolidate_all(self):
        """Consolidates historical 2021 data with new parsed 2022, 2023, 2024, 2025 records."""
        # 1. Read existing 2021 records from master CSV to preserve them
        records_2021 = []
        if os.path.exists(self.master_csv_path):
            print("Reading historical 2021 records from master CSV...")
            try:
                with open(self.master_csv_path, mode='r', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        if int(row["year"]) == 2021:
                            records_2021.append(row)
                print(f"-> Read {len(records_2021)} historical 2021 records.")
            except Exception as e:
                print(f"Warning: failed to read master CSV: {e}")
                
        # 2. Parse all other years
        self.build_global_lookup_from_pdfs()
        records_2022 = self.parse_2022_pdf()
        records_2023 = self.parse_2023_pdf()
        records_2024 = self.parse_2024_chunks()
        records_2025_final = self.parse_2025_pdf()
        records_2025_first = self.parse_2025_first_phase_pdf()
        
        # Merge all
        all_records = []
        
        # Standardize 2021 records to Dict format
        for r in records_2021:
            all_records.append({
                "year": int(r["year"]),
                "college_code": r["college_code"],
                "college_name": r["college_name"],
                "place": r["place"],
                "district": r["district"],
                "coed": r["coed"],
                "college_type": r["college_type"],
                "branch_code": r["branch_code"],
                "branch_name": r["branch_name"],
                "category": r["category"],
                "gender": r["gender"],
                "cutoff_rank": int(r["cutoff_rank"]),
                "affiliation": r["affiliation"]
            })
            
        all_records.extend(records_2022)
        all_records.extend(records_2023)
        all_records.extend(records_2024)
        # Add final phase first (takes priority), then first phase
        all_records.extend(records_2025_final)
        all_records.extend(records_2025_first)
        
        # 2.5 Normalize metadata across all years
        all_records = self.normalize_metadata(all_records)
        
        # 3. Apply Strict Guardrails & Validation
        print("Validating and deduplicating final master dataset...")
        valid_records = []
        duplicate_keys = set()
        invalid_ranks_count = 0
        null_fields_count = 0
        excluded_pharmacy = 0
        
        for r in all_records:
            # Rank boundary validation (1 to 250000)
            if r["cutoff_rank"] <= 0 or r["cutoff_rank"] > 250000:
                invalid_ranks_count += 1
                continue
                
            # Exclude pharmacy
            if r["branch_code"].upper() in self.pharmacy_keywords or "PHARM" in r["branch_name"].upper():
                excluded_pharmacy += 1
                continue
                
            # Missing critical fields
            if not r["college_code"] or not r["branch_code"] or not r["category"] or not r["gender"]:
                null_fields_count += 1
                continue
                
            # Deduplication
            unique_key = (r["year"], r["college_code"], r["branch_code"], r["category"], r["gender"])
            if unique_key in duplicate_keys:
                continue
            duplicate_keys.add(unique_key)
            
            valid_records.append(r)
            
        print("Validation Summary:")
        print(f"  - Total records passed: {len(valid_records)}")
        print(f"  - Excluded invalid cutoff ranks: {invalid_ranks_count}")
        print(f"  - Excluded incomplete records: {null_fields_count}")
        print(f"  - Excluded pharmacy records: {excluded_pharmacy}")
        print(f"  - Deduplicated count: {len(all_records) - len(valid_records) - invalid_ranks_count - null_fields_count - excluded_pharmacy}")
        
        # 4. Save consolidated dataset
        fieldnames = [
            "year", "college_code", "college_name", "place", "district",
            "coed", "college_type", "branch_code", "branch_name",
            "category", "gender", "cutoff_rank", "affiliation"
        ]
        print(f"Saving final consolidated master dataset to: {self.master_csv_path}")
        with open(self.master_csv_path, mode='w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(valid_records)
        
        # 5. Validation summary
        try:
            import pandas as pd
            df = pd.DataFrame(valid_records)
            print("\n=== Final Validation ===")
            print(f"Total records: {len(df)}")
            yearly = df.groupby('year').agg(
                records=('college_code', 'size'),
                colleges=('college_code', 'nunique'),
                branches=('branch_code', 'nunique')
            )
            print(yearly.to_string())
            nv = df.groupby('college_code')['college_name'].nunique()
            multi = nv[nv > 1]
            print(f"\nColleges with multiple name variants: {len(multi)}")
            if len(multi) > 0:
                for code in multi.index[:5]:
                    names = df[df['college_code'] == code]['college_name'].unique()
                    print(f"  {code}: {list(names)}")
        except ImportError:
            pass
            
        print("\nPipeline execution complete!")

    def run(self):
        self.consolidate_all()

if __name__ == "__main__":
    pipeline = EAPCETDataPipeline()
    pipeline.run()
