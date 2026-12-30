"""Conservative normalization for short chat-style document requests."""
import re
from string import ascii_lowercase
from metadata import ORDINALS

COMMON = set(ORDINALS) | set("""
semester grade card marksheet gradecard marks sheet result results bonafide
certificate enrollment verification student university college transcript
proof studying scholarship funding financial support assistance stipend
invoice receipt payment insurance passport flight ticket booking agreement
contract resume medical report bank statement salary travel itinerary
""".split())

LEAD = re.compile(
    r"^(?:(?:hey|hi|please|pls|plz|kindly|can you|could you|would you|i want|i need|"
    r"i(?:'m| am) looking for|i think it was|do you have|send|share|show|find|get|"
    r"give|pull up|look up|fetch|me|that|the|my|a|an|(?:pdf|document|file) (?:about|for|of|with)|copy of)\b[\s,?!]*)+",
    re.I)
TAIL = re.compile(
    r"\s+(?:(?:that )?(?:(?:i|you|we) )?(?:sent|shared|uploaded)(?: (?:me|you))?"
    r"(?: (?:on|via|in) (?:whatsapp|this chat))?|please|pls|plz|again)[?!. ]*$",re.I)


def edits(word):
    """Generate single character edits including adjacent transpositions."""
    for i in range(len(word)+1):
        left,right = word[:i],word[i:]
        if right:
            yield left+right[1:]
        if len(right)>1:
            yield left+right[1]+right[0]+right[2:]
        for ch in ascii_lowercase:
            yield left+ch+right
            if right:
                yield left+ch+right[1:]


def normalize(text, vocabulary, stop=()):
    cleaned = LEAD.sub('',text).strip() or text
    for _ in range(3):
        cleaned = TAIL.sub('',cleaned)
    cleaned = re.sub(r"\b(\w+)[’']s\b",r'\1',cleaned)
    changes = {}
    def fix_grade(match):
        changes[match[0].lower()] = 'grade card'
        return 'grade card'
    cleaned = re.sub(r'\bgrad cards?\b',fix_grade,cleaned,flags=re.I)

    def correct(match):
        word = match[0].lower()
        if word in stop or word in ('never','without','not','cancelled','rejected','sent','shared','uploaded'):
            return match[0]
        if not 4<=len(word)<=24 or word in COMMON or word in vocabulary:
            return match[0]
        candidates = set(edits(word))
        options = candidates & COMMON or (candidates & vocabulary).difference(stop)
        if len(options)!=1:
            return match[0]
        replacement = options.pop()
        changes[word] = replacement
        return replacement
    cleaned = re.sub(r'\b[a-zA-Z]+\b',correct,cleaned)
    if re.search(r'\bsem(?:ester)?\b|\dsem\b|\bsem\d',cleaned,re.I):
        cleaned = re.sub(r'\b(?:marks|results?|grades)\b(?!\s*sheet)', 'grade card',cleaned,flags=re.I)
    return cleaned.strip() or text,changes
