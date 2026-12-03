"""Portuguese legislative citations, calendar dates and euro amounts."""
import re
from bisect import bisect_left
from datetime import date
from decimal import Decimal
from functools import lru_cache

ORD = r"(?:\s*\.?\s*[º°ª])?"
NUM_PREFIX = r"n(?:[úu]meros?|\.?\s*[º°o]s?\.?|s\.?)?"
ARTICLE = re.compile(r"\b(?:artigos?|arts?\.?(?:[º°]s?\.?)?)\s*(?=\d)", re.I)
ITEM = re.compile(rf"(\d{{1,4}}){ORD}(?:\s*[-–]\s*([a-z])\b)?", re.I)
SEP = re.compile(r"\s*(,?\s*\be\b|,|\ba\b)\s*", re.I)
NUMBER = re.compile(rf"(?:\s*,?\s*{NUM_PREFIX}\s*|\s*/\s*)(\d+){ORD}", re.I)
LETTER = re.compile(
    r"(?:\s*,?\s*(?:alíneas?|als?\.?)\s*|\s*/\s*)([a-z])\b\s*\)?", re.I)

NAMES = {
    "CC": r"(?:c[óo]digo|c[óo]d\.?|c\.)\s*civil|ccivil",
    "CPC1961": r"anterior CPC|CPC (?:de 1961|revogado)",
    "CPC": r"(?:c[óo]digo|cód\.?)\s+(?:de\s+)?proc(?:esso|\.)\s+civil|n?c\.?\s*p\.?\s*civil|NCPC",
    "CP": r"(?:código|cód\.?|c\.)\s*penal",
    "CPP": r"(?:código|cód\.?)\s+(?:de\s+)?proc(?:esso|\.)\s+penal|cppenal",
    "CRP": r"constituição(?: da república portuguesa)?",
    "CPTA": r"código de processo nos tribunais administrativos",
    "CPT": r"código de processo do trabalho", "CT": r"código do trabalho",
    "CPA": r"código do procedimento administrativo", "CE": r"(?:código da|c\.)\s*estrada",
    "CIRE": r"código da insolvência e da recuperação de empresas",
    "CSC": r"código das sociedades comerciais", "RCP": r"regulamento das custas processuais",
    "NRAU": r"novo regime do arrendamento urbano", "RGPTC": r"regime geral do processo tutelar cível",
    "RGCO": r"RGCOC|regime geral das contra.?ordenações", "CCP": r"código dos contratos públicos",
    "LAD": r"lei antidopagem no desporto", "LCS": r"RJCS|(?:lei|regime jurídico) do contrato de seguro",
    "EAJ": r"estatuto do administrador judicial", "RDSP": r"regulamento de dispensa de segredo profissional",
    "CEPMPL": r"CEP|código d[ae] execução das penas e medidas privativas da liberdade",
    "LOSJ": r"lei da organização do sistema judiciário", "LDC": r"lei d[ae] defesa do consumidor",
    "LAV": r"lei da arbitragem voluntária", "CPPT": r"código de procedimento e de processo tributário",
    "CRPREDIAL": r"c\.?\s*r\.?\s*predial|código do registo predial",
    "LAT": r"lei dos acidentes de trabalho", "EMJ": r"estatuto dos magistrados judiciais",
    "LPCJP": r"lei de protec?ção de crianças e jovens em perigo", "NRFGS": r"novo regime do fundo de garantia salarial",
}
TYPES = {"decreto legislativo regional": "DLR", "decreto regulamentar": "DR", "decreto-lei": "DL",
         "lei orgânica": "LO", "portaria": "P", "lei": "L", "dl": "DL"}
NUMBERED = (r"(?P<type>" + "|".join(TYPES) + rf")\s*(?:{NUM_PREFIX}\s*)?"
            r"(?P<serial>\d+(?:-[A-Z])?)/(?P<year>\d{4}|\d{2})")
ALIASES = {"L81/2021": "LAD", "L22/2013": "EAJ", "L62/2013": "LOSJ", "L24/1996": "LDC",
           "L63/2011": "LAV", "L98/2009": "LAT", "L147/1999": "LPCJP", "DL59/2015": "NRFGS"}
# Longer forms win when two acts start at the same position.
def abbreviation(code):
    """Turn an abbreviation into a pattern that also matches it with dots and spaces, e.g.
    'CPC' also matches 'C.P.C.' and 'C. P. C.'.

    Returns: the regular expression as a string.
    Called by: the module code that builds the pattern of the act abbreviations (ACT).
    """
    return r"(?:\.\s*)?".join(code)

FORMS = list(NAMES.items()) + [(f"abbr_{code}", abbreviation(code))
                              for code in sorted(NAMES, key=len, reverse=True)]
ACT = re.compile("|".join([f"(?P<{code}>{pattern})" for code, pattern in FORMS] + [NUMBERED]), re.I)
# Searching every word of a full ruling with a capture group for every code
# is expensive. Identify the span first and parse only the matched strings.
ACT_SCAN = re.compile(r"\b(?:" + "|".join([pattern for _, pattern in FORMS] + [NUMBERED])
                      + r")(?!\w)", re.I)
LINK = re.compile(r"\s*[,;]?\s*(?:(?:todos?|ambos|ambas|todas)\s+)?(?:(?:d[oa]s?|no|na|pelo|ao)\s+)?", re.I)
EXCLUDED = re.compile(r"\s*,?\s*(?:d[oa]\s+)?(?:petição|pi\b|contestação|cedh|tfue|diretiva|regulamento\s*\(ue\)|convenção)", re.I)


@lru_cache(maxsize=4096)
def act_name(text):
    """Turn the name of an act as written in the text into its canonical code, e.g. 'Código
    de Processo Civil' -> 'CPC', 'Lei n.º 98/2009' -> 'L98/2009'.

    Returns: the canonical code of the act.
    Called by: citations(), for the act that follows or precedes each list of articles.
    """
    match = ACT.fullmatch(text)
    if match["serial"]:
        year = int(match["year"])
        if year < 100:
            year += 1900 if year >= 30 else 2000
        code = f"{TYPES[match['type'].lower()]}{match['serial'].upper()}/{year}"
        return ALIASES.get(code, code)
    return match.lastgroup.removeprefix("abbr_")


def qualifiers(text, pos):
    """Read the paragraph numbers and letters that follow an article at position pos,
    including lists and ranges, e.g. 'n.º 2, al. c)' -> '/2/c'.

    Returns: (list of suffixes such as ['/2/c'], or [''] if there are none; the position
      after them).
    Called by: citations(), for each article of a list.
    """
    nums, letters = [], []
    m = NUMBER.match(text, pos)
    if m:
        nums.append(m[1])
        pos = m.end()
        while sep := SEP.match(text, pos):
            # An ordinal following a comma generally starts the next article.
            item = re.match(r"(\d+)(?![\d.º°])", text[sep.end():])
            if not item:
                break
            end = int(item[1])
            if sep[1].strip() == "a" and int(nums[-1]) < end <= int(nums[-1])+100:
                nums.extend(map(str, range(int(nums[-1])+1, end+1)))
            else:
                nums.append(item[1])
            pos = sep.end()+item.end()
    m = LETTER.match(text, pos)
    if m:
        letters.append(m[1].lower())
        pos = m.end()
        while sep := SEP.match(text, pos):
            item = re.match(r"([a-z])\s*\)", text[sep.end():], re.I)
            if not item:
                break
            last = item[1].lower()
            if sep[1].strip() == "a":
                letters.extend(map(chr, range(ord(letters[-1])+1, ord(last)+1)))
            else:
                letters.append(last)
            pos = sep.end()+item.end()
    if not nums:
        return [""], pos
    tails = ["/"+n for n in nums]
    if letters:
        tails = tails[:-1] + [tails[-1]+"/"+letter for letter in letters]
    return tails, pos


def citations(text):
    """Find every article cited in a text, with its paragraph and letter, and attach it to
    its act: the act written right after the list, or else the last act named before it
    ('?' if none). Ranges such as 'arts. 358 a 361' are expanded, and citations of the
    parties' pleadings are skipped.

    Returns: a sorted list of canonical citations such as 'CPP:410/2/c'.
    Calls: qualifiers(), for the paragraphs and letters, and act_name(), for the act.
    Called by: entities().
    """
    acts = list(ACT_SCAN.finditer(text))
    starts = [m.start() for m in acts]
    found = set()
    for marker in ARTICLE.finditer(text):
        pos, previous, separator = marker.end(), None, ""
        articles = []
        while item := ITEM.match(text, pos):
            n = item[1] + ("-"+item[2].upper() if item[2] else "")
            if separator == "a" and previous and previous.isdigit() and n.isdigit():
                if int(previous) < int(n) <= int(previous)+500:
                    articles.extend(map(str, range(int(previous)+1, int(n))))
            tails, pos = qualifiers(text, item.end())
            articles.extend(n+t for t in tails)
            previous = n
            sep = SEP.match(text, pos)
            if not sep or not ITEM.match(text, sep.end()):
                break
            pos, separator = sep.end(), sep[1].strip().lower()
        if not articles or EXCLUDED.match(text, pos):
            continue
        i = bisect_left(starts, pos)
        if i < len(acts) and LINK.fullmatch(text, pos, starts[i]):
            act = act_name(acts[i].group())
        else:
            j = bisect_left(starts, marker.start()) - 1
            act = act_name(acts[j].group()) if j >= 0 else "?"
        found.update(f"{act}:{n}" for n in articles)
    return sorted(found)


MONTHS = "janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro".split()
DATE = re.compile(r"\b(?:(\d{4})-(\d{2})-(\d{2})|(\d{1,2})([./-])(\d{1,2})\5(\d{4})|"
                  r"(\d{1,2})\s+de\s+(" + "|".join(MONTHS) + r")\s+de\s+(\d{4}))\b", re.I)
VALUE = r"(?:\d{1,3}(?:[.\u00a0 ]\d{3})+|\d+)(?:,\d{1,2})?"
MONEY = re.compile(rf"(?:€\s*({VALUE})(?![\d,])|(?<![\d.,])({VALUE})\s*(?:€|euros?\b))", re.I)


def entities(text):
    """Extract the cited provisions, dates and euro amounts of a text.

    Returns: {'citations': [...], 'dates': [ISO dates], 'amounts_eur': [amounts]}.
    Calls: citations().
    Called by: extract.py (evaluate(), extract_record(), main()) and demo.analyse().
    """
    dates = set()
    for m in DATE.finditer(text):
        if m[1]:
            y, month, day = m[1], m[2], m[3]
        elif m[4]:
            y, month, day = m[7], m[6], m[4]
        else:
            y, month, day = m[10], MONTHS.index(m[9].lower())+1, m[8]
        try:
            dates.add(date(int(y), int(month), int(day)).isoformat())
        except ValueError:
            continue
    amounts = {format(Decimal(re.sub(r"[.\s]", "", m[1] or m[2]).replace(",", ".")), ".2f")
               for m in MONEY.finditer(text)}
    return {"citations": citations(text), "dates": sorted(dates), "amounts_eur": sorted(amounts)}

