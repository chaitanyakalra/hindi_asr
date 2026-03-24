import os
import pandas as pd

def fix_mojibake(text):
    if not isinstance(text, str):
        return text
    
    # This dictionary maps characters from Windows-1252 that are not in Latin-1
    # back to their original byte values in the 0x80-0x9F range.
    # This is essential for fixing Hindi mojibake correctly.
    win1252_map = {
        0x20ac: 0x80, 0x201a: 0x82, 0x0192: 0x83, 0x201e: 0x84,
        0x2026: 0x85, 0x2020: 0x86, 0x2021: 0x87, 0x02c6: 0x88,
        0x2030: 0x89, 0x0160: 0x8a, 0x2039: 0x8b, 0x0152: 0x8c,
        0x017d: 0x8e, 0x2018: 0x91, 0x2019: 0x92, 0x201c: 0x93,
        0x201d: 0x94, 0x2022: 0x95, 0x2013: 0x96, 0x2014: 0x97,
        0x02dc: 0x98, 0x2122: 0x99, 0x0161: 0x9a, 0x203a: 0x9b,
        0x0153: 0x9c, 0x017e: 0x9e, 0x0178: 0x9f
    }
    
    try:
        # Step 1: Convert characters to raw bytes
        # If it's 0-255, we take as is. 
        # If it's one of the Windows-1252 special characters, we map it back.
        # Otherwise, we keep as is (which will likely fail utf-8 decoding later)
        raw_bytes = bytes([win1252_map.get(ord(c), ord(c)) for c in text if ord(c) < 256 or ord(c) in win1252_map])
        
        # Step 2: Decode raw bytes as UTF-8
        # If the text was mojibake, this will restore the original Hindi.
        # If it wasn't valid UTF-8, this will fail.
        fixed_text = raw_bytes.decode('utf-8')
        
        # If nothing changed, return original
        if fixed_text == text:
            return text
        
        return fixed_text
    except:
        # If anything goes wrong, it's probably already correct Hindi or not mojibake
        return text

def process_csv_files(directory):
    for filename in sorted(os.listdir(directory)):
        if filename.endswith('.csv'):
            file_path = os.path.join(directory, filename)
            print(f"Processing {filename}...")
            
            try:
                # Read with UTF-8 as it's the standard container
                df = pd.read_csv(file_path, encoding='utf-8')
                
                # Apply fix to object columns
                for col in df.select_dtypes(include=['object']):
                    orig_vals = df[col].copy()
                    df[col] = df[col].apply(fix_mojibake)
                    
                    changes = (df[col] != orig_vals).sum()
                    if changes > 0:
                        print(f"  Column '{col}': Fixed {changes} rows")
                
                # Save as UTF-8 with BOM for Excel
                df.to_csv(file_path, index=False, encoding='utf-8-sig')
                print(f"Successfully processed {filename}")
                
            except Exception as e:
                print(f"Failed to process {filename}: {e}")

if __name__ == "__main__":
    results_dir = r"c:\Users\chiat\Documents\GitHub\hindi_asr\resultsQ1"
    process_csv_files(results_dir)