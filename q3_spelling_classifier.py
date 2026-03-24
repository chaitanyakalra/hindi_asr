"""
Q3 Hindi Spelling Classifier
==============================
5-layer pipeline to classify 177,508 unique Hindi words as
'correct_spelling' or 'incorrect_spelling' with a confidence score.

Layers:
  1. Hard incorrect rules          → HIGH confidence, INCORRECT
  2. Dictionary lookup             → HIGH confidence, CORRECT
  3. Devanagari orthographic rules → MEDIUM confidence
  4. Transliterated-English heur.  → MEDIUM confidence, CORRECT
  5. Fallback                      → LOW confidence
"""

import re
import os
import csv
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants / Unicode helpers
# ---------------------------------------------------------------------------

DEVA_START = 0x0900
DEVA_END   = 0x097F

# Devanagari character categories (Unicode ranges)
DEVA_VOWELS      = set(range(0x0904, 0x0915))   # अ आ इ …
DEVA_CONSONANTS  = set(range(0x0915, 0x0940))   # क ख ग …  (approx)
DEVA_MATRAS      = set(range(0x093E, 0x094D))   # ा ि ी ु ू … (vowel signs)
HALANT           = 0x094D   # ्
ANUSVARA         = 0x0902   # ं
VISARGA          = 0x0903   # ः
NUKTA            = 0x093C   # ़
CHANDRABINDU     = 0x0901   # ँ
DANDA            = 0x0964   # ।
DOUBLE_DANDA     = 0x0965   # ॥

# Characters that are fine inside Devanagari words
ALLOWED_NON_ALPHA = {
    chr(ANUSVARA), chr(VISARGA), chr(NUKTA), chr(CHANDRABINDU),
    chr(HALANT), '\u200b',  # zero-width space (sometimes in data)
}

# Punctuation that should NOT appear inside/attached to a word
_BAD_PUNCT_CHARS = (
    r'.,;:!\?'           # ASCII punctuation
    r'\u0964\u0965'      # danda, double danda ।  ॥
    r'\u2026'            # ellipsis …
    r'\(\)\[\]\{\}'      # brackets
    r'#@&\*%\^=\+<>\|~'  # misc symbols
    r'\u002D\u2013\u2014' # hyphens / dashes
    r'\u0022\u0027'      # " '
    r'\u201c\u201d\u2018\u2019'  # curly quotes
)
BAD_PUNCT_RE = re.compile('[' + _BAD_PUNCT_CHARS + ']')

DIGIT_RE = re.compile(r'[\d\u0966-\u096F]')  # ASCII + Devanagari digits

# ---------------------------------------------------------------------------
# Layer 2: Dictionary
# ---------------------------------------------------------------------------

def build_dictionary() -> set:
    """Build a Hindi word dictionary from multiple hard-coded sources."""
    words = set()

    # --- Source 1: common Hindi function words / stopwords (hand-curated) ---
    function_words = """
    का की के को कि कर से ने पर हैं है था थी थे और या भी तो यह वह इस उस
    एक दो तीन चार पाँच बड़ा छोटा अच्छा बुरा नया पुराना
    नहीं कोई कुछ सब सभी हर जो जब जहाँ जैसे क्योंकि लेकिन
    मैं हम आप तुम वे ये मेरा मेरी मेरे हमारा हमारी हमारे
    आपका आपकी आपके तुम्हारा तुम्हारी उनका उनकी
    होना होता होती होते हो हूँ था थे थी रहा रही रहे
    करना करता करती करते कर करो करें किया की करेगा करेगी
    जाना जाता जाती जाते जा जाओ जाएं गया गई गए जाएगा
    देना देता देती देते दे दो दें दिया दी दिए देगा
    लेना लेता लेती लेते ले लो लें लिया ली लिए लेगा
    आना आता आती आते आ आओ आएं आया आई आए आएगा
    सकना सकता सकती सकते सकें सका सकी सके
    चाहना चाहता चाहती चाहते चाहें चाहा चाही चाहे
    रखना रखता रखती रखते रखें रखा रखी रखे
    बनना बनता बनती बनते बनें बना बनी बने
    मिलना मिलता मिलती मिलते मिलें मिला मिली मिले
    पाना पाता पाती पाते पाएं पाया पाई पाए
    अब कब क्यों कैसे कहाँ कौन कितना किसका
    इसलिए इसीलिए तभी तब वहाँ यहाँ वैसे ऐसे
    बहुत काफ़ी ज़्यादा कम बस सिर्फ़ केवल भी ही
    ऊपर नीचे अंदर बाहर आगे पीछे साथ बिना
    दिन रात समय साल महीना घंटा मिनट
    लोग देश दुनिया काम बात घर परिवार
    पैसा पैसे रुपया रुपये
    स्कूल कॉलेज अस्पताल बाज़ार दुकान
    खाना पानी चाय दूध चीनी नमक तेल
    बच्चा बच्चे बच्ची माँ बाप भाई बहन बेटा बेटी पिता
    आदमी औरत लड़का लड़की महिला पुरुष
    शहर गाँव सड़क मकान कमरा दरवाज़ा खिड़की
    हाँ जी नहीं ठीक अच्छा बढ़िया
    आज कल परसों कभी हमेशा अक्सर शायद ज़रूर
    पहले बाद तक जब तब जहाँ वहाँ
    बहुत थोड़ा थोड़ी सारा सारी सारे
    हिंदी भाषा शब्द वाक्य अर्थ
    नाम काम राम श्याम
    """.split()
    words.update(w.strip() for w in function_words if w.strip())

    # --- Source 2: common verb root + tense/person suffixes (morphological) ---
    # Build inflected forms of ~200 common verb roots
    verb_roots = [
        "कर", "जा", "आ", "दे", "ले", "हो", "रख", "बन", "मिल",
        "पा", "सुन", "बोल", "चल", "बैठ", "उठ", "पड़", "खा",
        "पी", "सो", "जाग", "देख", "समझ", "सीख", "पढ़", "लिख",
        "बोल", "सुन", "सोच", "जान", "मान", "भेज", "लगा", "लाग",
        "भूल", "याद", "पूछ", "बता", "दिखा", "सिखा",
        "बना", "मना", "उड़", "दौड़", "खेल", "हँस", "रो",
        "चाह", "सक", "खुल", "बंद", "खोल", "मिला", "भेज",
        "मनाना", "घूम", "गा", "नाच", "कूद",
    ]
    suffixes = [
        "ना", "ता", "ती", "ते", "ता", "ता", "ती",
        "या", "यी", "ए", "ई",
        "ेगा", "ेगी", "ेंगे", "ेंगी",
        "ो", "ें", "ोगे", "ोगी",
        "वाना", "वाता", "वाती", "वाते",
        "ाना", "ाता", "ाती", "ाते",
        "कर", "के", "ी", "ा",
    ]
    for root in verb_roots:
        words.add(root + "ना")  # infinitive
        for suf in suffixes:
            words.add(root + suf)

    # --- Source 3: common nouns with case endings ---
    noun_roots = [
        "लड़क", "बच्च", "औरत", "आदम", "महिल", "पुरुष", "दोस्त",
        "घर", "जगह", "बात", "काम", "नाम", "दिन", "साल", "वक्त",
        "पैस", "रुपय", "दुकान", "बाज़ार", "शहर", "गाँव",
        "स्कूल", "कॉलेज", "नौकर", "काम", "ज़िंदग",
    ]
    noun_suffixes = ["", "ा", "े", "ी", "ों", "ाएं", "एं"]
    for root in noun_roots:
        for suf in noun_suffixes:
            w = root + suf
            if w:
                words.add(w)

    return words


HINDI_DICT = build_dictionary()


# ---------------------------------------------------------------------------
# Layers implementation
# ---------------------------------------------------------------------------

def classify_word(word: str):
    """
    Returns (label, confidence, reason) for a single word.
    label      : 'correct_spelling' | 'incorrect_spelling'
    confidence : 'high' | 'medium' | 'low'
    reason     : short string
    """
    w = word.strip()

    # -----------------------------------------------------------------------
    # LAYER 1 — Hard incorrect rules (HIGH confidence)
    # -----------------------------------------------------------------------

    # 1a. Contains attached punctuation
    if BAD_PUNCT_RE.search(w):
        return 'incorrect_spelling', 'high', 'contains attached punctuation/symbol'

    # 1b. Contains digits (Devanagari or ASCII)
    if DIGIT_RE.search(w):
        return 'incorrect_spelling', 'high', 'contains digit'

    # 1c. Empty or single character
    if len(w) <= 1:
        return 'incorrect_spelling', 'high', 'too short (≤1 char)'

    # 1d. Check every character is in Devanagari block or allowed extras
    for ch in w:
        cp = ord(ch)
        if DEVA_START <= cp <= DEVA_END:
            continue  # Devanagari block char → OK
        if ch in ALLOWED_NON_ALPHA:
            continue
        # Zero-width chars
        if cp in (0x200B, 0x200C, 0x200D, 0xFEFF):
            return 'incorrect_spelling', 'high', 'contains zero-width or BOM character'
        # Anything else
        return 'incorrect_spelling', 'high', f'non-Devanagari character: U+{cp:04X}'

    # 1e. Starts or ends with Halant ्
    if w[0] == chr(HALANT) or w[-1] == chr(HALANT):
        return 'incorrect_spelling', 'high', 'word starts or ends with halant (्)'

    # 1f. Starts with a matra (vowel sign) — impossible, must follow consonant
    if ord(w[0]) in DEVA_MATRAS:
        return 'incorrect_spelling', 'high', 'word starts with a vowel matra'

    # 1g. Double matra sequences (two vowel matras in a row)
    for i in range(len(w) - 1):
        if ord(w[i]) in DEVA_MATRAS and ord(w[i+1]) in DEVA_MATRAS:
            return 'incorrect_spelling', 'high', 'consecutive vowel matras (illegal Devanagari)'

    # 1h. Halant not followed by a consonant
    for i in range(len(w) - 1):
        if ord(w[i]) == HALANT:
            nxt = ord(w[i+1])
            if nxt in DEVA_MATRAS or nxt in (ANUSVARA, VISARGA, CHANDRABINDU, HALANT):
                return 'incorrect_spelling', 'high', 'halant followed by non-consonant'

    # -----------------------------------------------------------------------
    # LAYER 2 — Dictionary lookup (HIGH confidence correct)
    # -----------------------------------------------------------------------
    if w in HINDI_DICT:
        return 'correct_spelling', 'high', 'found in Hindi dictionary'

    # -----------------------------------------------------------------------
    # LAYER 3 — Devanagari morphological / suffix patterns (MEDIUM confidence)
    # -----------------------------------------------------------------------

    # 3a. Valid verb / noun suffixes that strongly suggest correct Hindi word
    CORRECT_SUFFIXES = [
        # Verb forms
        'ना', 'ता', 'ती', 'ते', 'या', 'यी', 'ए', 'ई',
        'ेगा', 'ेगी', 'ेंगे', 'ेंगी', 'ेंगे',
        'ाया', 'ाई', 'ाए',
        'कर', 'के', 'ने', 'ो', 'ें',
        # Noun / adjective endings
        'ता', 'ती', 'ता', 'ता',
        'ाई', 'ाव', 'ान', 'ार', 'ाना', 'ाई',
        'ों', 'ाओं', 'ियाँ', 'ियों',
        'ता', 'त्व', 'ता', 'ता',
        # Postpositions / case markers
        'वाला', 'वाली', 'वाले', 'वालों',
        'पन', 'हट', 'कर', 'भर',
        'िया', 'ियाँ',
    ]

    # Check for valid suffix → MEDIUM correct
    for suf in CORRECT_SUFFIXES:
        if w.endswith(suf) and len(w) > len(suf) + 1:
            return 'correct_spelling', 'medium', f'valid Hindi suffix "-{suf}"'

    # 3b. Words that look like phonetically random consonant clusters (gibberish check)
    # Count halants (virama): > 3 halants in a short word is suspicious
    halant_count = w.count(chr(HALANT))
    if halant_count > 3 and len(w) < 8:
        return 'incorrect_spelling', 'medium', f'excessive halants ({halant_count}) → likely gibberish'

    # 3c. Repeated identical consonant sequences (stutter-like errors e.g. 'रोधरवप')
    # Check if word has ZERO matras AND ZERO anusvara → pure consonants, suspicious
    vowel_chars = set(chr(c) for c in DEVA_MATRAS)
    vowel_chars.update(chr(c) for c in DEVA_VOWELS)
    vowel_chars.add(chr(ANUSVARA))
    has_vowel_sound = any(c in vowel_chars for c in w)
    if not has_vowel_sound and len(w) > 3:
        return 'incorrect_spelling', 'medium', 'no vowel sounds → likely consonant-only gibberish'

    # 3d. Extremely long words (> 20 chars) are likely concatenated errors
    if len(w) > 20:
        return 'incorrect_spelling', 'medium', f'unusually long word ({len(w)} chars)'

    # -----------------------------------------------------------------------
    # LAYER 4 — Transliterated-English heuristics (MEDIUM confidence correct)
    # -----------------------------------------------------------------------

    # Common English-origin suffixes in Devanagari
    ENG_SUFFIXES = [
        'िंग',    # -ing  (फ्रीजिंग, मार्केटिंग)
        'शन',    # -tion  (एक्शन, फंक्शन)
        'शन',    # also -tion
        'संट',   # -cent / -sent
        'मेंट',  # -ment
        'नेस',   # -ness
        'लिटी',  # -lity
        'बिलिटी',# -bility
        'कल',    # -cal
        'क्स',   # -x, -ks
        'लर',    # -ler
        'टर',    # -ter
        'टल',    # -tle
        'रल',    # -ral
        'फुल',   # -ful
        'लेस',   # -less
        'नेट',   # -net / -nate
        'ग्राम', # -gram
        'स्कोप', # -scope
        'फोन',   # phone
        'मीटर',  # -meter
    ]
    for suf in ENG_SUFFIXES:
        if w.endswith(suf) and len(w) > len(suf):
            return 'correct_spelling', 'medium', f'English borrowing with suffix "-{suf}" (Devanagari transliteration)'

    # Common English prefixes in Devanagari (suggesting transliteration)
    ENG_PREFIXES = [
        'हार्ड', 'सॉफ्ट', 'नेट', 'वेब', 'ऑन', 'ऑफ', 'प्रो', 'सुपर',
        'हाइ', 'माइक्रो', 'मैक्रो', 'इंटर', 'इंट्रा', 'एक्स',
        'ऑटो', 'इलेक्ट्रो', 'टेलि', 'मल्टि',
    ]
    for pre in ENG_PREFIXES:
        if w.startswith(pre):
            return 'correct_spelling', 'medium', f'English borrowing with prefix "{pre}" (Devanagari transliteration)'

    # -----------------------------------------------------------------------
    # LAYER 5 — Fallback: LOW confidence
    # -----------------------------------------------------------------------
    # Words here are valid Devanagari but neither confirmed nor denied.
    # Likely: proper nouns, rare words, regional words, partial words.

    # Slight bias: if word is 4+ chars with no obvious issues, lean correct
    if len(w) >= 4:
        return 'correct_spelling', 'low', 'valid Devanagari structure; not in dictionary — possibly proper noun, rare, or regional word'
    else:
        return 'incorrect_spelling', 'low', 'short word not in dictionary — possibly truncated or misspelled'


# ---------------------------------------------------------------------------
# Main: run on full dataset
# ---------------------------------------------------------------------------

def main():
    input_path  = Path('Unique Words Data.xlsx')
    out_dir     = Path('resultsQ3')
    out_dir.mkdir(exist_ok=True)

    print('Reading Excel file…')
    df = pd.read_excel(input_path)
    words = df['word'].dropna().astype(str).tolist()
    print(f'  Total words: {len(words):,}')

    print('Classifying…')
    labels, confidences, reasons = [], [], []
    for w in words:
        label, conf, reason = classify_word(w)
        labels.append(label)
        confidences.append(conf)
        reasons.append(reason)

    df_out = pd.DataFrame({
        'word':       words,
        'label':      labels,
        'confidence': confidences,
        'reason':     reasons,
    })

    # ---- Summary ----
    n_correct   = (df_out['label'] == 'correct_spelling').sum()
    n_incorrect = (df_out['label'] == 'incorrect_spelling').sum()
    n_high      = (df_out['confidence'] == 'high').sum()
    n_medium    = (df_out['confidence'] == 'medium').sum()
    n_low       = (df_out['confidence'] == 'low').sum()

    print()
    print('=' * 50)
    print(f'  Correct spelling :  {n_correct:>7,}  ({100*n_correct/len(words):.1f}%)')
    print(f'  Incorrect spelling: {n_incorrect:>7,}  ({100*n_incorrect/len(words):.1f}%)')
    print(f'  HIGH confidence :   {n_high:>7,}  ({100*n_high/len(words):.1f}%)')
    print(f'  MEDIUM confidence:  {n_medium:>7,}  ({100*n_medium/len(words):.1f}%)')
    print(f'  LOW confidence :    {n_low:>7,}  ({100*n_low/len(words):.1f}%)')
    print('=' * 50)

    # ---- Save results ----
    csv_path = out_dir / 'q3_spelling_results.csv'
    bom_path = out_dir / 'q3_spelling_results_bom.csv'
    df_out.to_csv(csv_path, index=False, encoding='utf-8')
    df_out.to_csv(bom_path, index=False, encoding='utf-8-sig')
    print(f'\n  Results (UTF-8):      {csv_path}')
    print(f'  Results (BOM/Excel):  {bom_path}')

    # ---- Low-confidence sample ----
    low_df = df_out[df_out['confidence'] == 'low'].sample(
        min(50, (df_out['confidence'] == 'low').sum()), random_state=42
    )
    low_path = out_dir / 'q3_low_confidence_sample.csv'
    low_df.to_csv(low_path, index=False, encoding='utf-8-sig')
    print(f'  Low-confidence sample: {low_path}')

    # ---- Print breakdown of reasons ----
    print('\nTop 15 reasons:')
    top_reasons = df_out['reason'].value_counts().head(15)
    for reason, cnt in top_reasons.items():
        print(f'  {cnt:>7,}  {reason}')

    print('\nDone.')


if __name__ == '__main__':
    main()
