"""Evidence-based document fields and a small shared semantic vocabulary."""
import re
import numpy as np

# Labels, retrieval examples and document evidence. Never force a nearest label.
TOPICS = [
    ('Proof of enrollment', 'Proof that I am a student at a university',
     r'\b(?:bona\s*fide student|(?:certificate|verification) of enrol+ment|enrol+ment certificate|is (?:currently )?enrolled (?:in|at))\b'),
    ('Student verification', 'Student status verification certificate', r'\bstudent (?:status|verification)\b'),
    ('Undergraduate education', 'Undergraduate degree program at a college',
     r'\b(?:undergraduate|b\.?\s?tech|bachelor.s degree|bachelor of)\b'),
    ('Academic records', 'University academic records and transcripts', r'\b(?:academic year|transcript|grade report)\b'),
    ('Financial support', 'Proof of funding for studies through a scholarship or stipend',
     r'\b(?:scholarship|stipend|financial assistance|funding award)\b'),
    ('Payment receipt', 'Receipt confirming payment received',r'\b(?:payment receipt|payment received|amount paid)\b'),
    ('Invoice', 'Invoice for goods or services with amount due',r'\binvoice\b'),
    ('Health insurance', 'Medical insurance policy coverage',r'\b(?:health|medical) insurance\b'),
    ('Travel itinerary', 'Flight booking and travel itinerary',r'\b(?:flight booking|travel itinerary|boarding pass)\b'),
]
CERT = r'\bbona\s*fide certificate\b'
NEGATIVE = r'\b(?:not enrolled|no longer enrolled|not a bona\s*fide student|enrol+ment cancelled)\b'


class Tagger:
    def __init__(self, model):
        self.model = model
        if model:
            self.examples = np.stack([model.encode(example) for _,example,_ in TOPICS])

    def extract(self, body, vectors):
        fields = {}
        normalized = ' '.join(body.lower().split())
        certificate = re.search(CERT,normalized)
        if certificate:
            fields['document_type'] = 'Bonafide certificate'
        institution = re.search(
            r'(?m)^[ \t]*((?i:(?:national|indian) institute of technology|university of) [\w .,&-]{2,75}|[A-Z][\w .&-]{1,70} (?:University|UNIVERSITY))[ \t]*$',body)
        if institution:
            fields['institution'] = institution[1].strip()
        year = re.search(r'academic (?:year|session)\s*[:–-]?\s*(\d{4})\s*[-–—/]\s*(\d{4}|\d{2})\b',normalized)
        if year:
            fields['academic_year'] = year[1]+'–'+year[2]
        scores = np.full(len(TOPICS),-1.0)
        if self.model:
            for (blob,) in vectors:
                vector = np.frombuffer(blob,dtype='int8').astype('float32')
                scores = np.maximum(scores,self.examples @ vector / max(np.linalg.norm(vector),1e-9))
        tags = []
        enrolled = re.search(TOPICS[0][2],normalized) and not re.search(NEGATIVE,normalized)
        for i,(label,_,pattern) in enumerate(TOPICS):
            if i < 2 and re.search(NEGATIVE,normalized):
                continue
            if re.search(pattern,normalized) or (i==1 and enrolled) or scores[i]>=0.68:
                tags.append(label)
        if enrolled and not certificate:
            fields['document_type'] = 'Enrollment verification'
        return dict(fields,tags=tags)

    def query_tag(self, query):
        if not self.model or re.search(r'\d|\b(?:not|never|without|cancelled|rejected)\b',query,re.I):
            return None
        scores = self.examples @ self.model.encode(query)
        best = int(scores.argmax())
        # University affiliation alone does not establish student status.
        if best in (0,1) and not re.search(r'\b(?:students?|studying|study|enrol\w*|attending|pursuing)\b',query,re.I):
            return None
        if scores[best]>=0.80:
            return TOPICS[best][0]

# Match ordinal variants only in semester context, never inside an ID or a date.
ORDINALS = 'first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth'.split()
SEM_NUMBERS = {}
for number, word in enumerate(ORDINALS,1):
    suffix = {1:'st',2:'nd',3:'rd'}.get(number,'th')
    for form in (word,str(number),str(number)+suffix):
        SEM_NUMBERS[form] = number
_NUMBER = '|'.join(sorted(SEM_NUMBERS,key=len,reverse=True))
_SEM = r'sem(?:ester)?'
SEMESTER = re.compile(rf'\b(?:({_NUMBER})[ .:-]*{_SEM}|{_SEM}[ .:-]*({_NUMBER}))\b',re.I)
GRADE_CARD = re.compile(r'\b(?:grade[ -]*cards?|mark[ -]*sheets?)\b',re.I)


def semester_number(match):
    return SEM_NUMBERS[(match[1] or match[2]).lower()]


def academic_fields(name,body):
    filename = name.rsplit('/',1)[-1].replace('_',' ')
    text = ' '.join(body.split())
    grade = (GRADE_CARD.search(text) or GRADE_CARD.search(filename) or
             (re.search(r'\bsgpa\b|semester grade point average',text,re.I) and
              re.search(r'course code|grade point|credit',text,re.I)))
    numbers = {semester_number(m) for m in SEMESTER.finditer(text)}
    if not numbers and grade:
        numbers = {semester_number(m) for m in SEMESTER.finditer(filename)}
    fields = {}
    if len(numbers)==1:
        fields['semester'] = numbers.pop()
    if grade:
        fields['document_type'] = 'Grade card'
    return fields

TRANSCRIPT = re.compile(r'\b(?:(?:official|academic|university)\s+)*transcripts?(?:\s+of\s+records)?\b',re.I)
TRANSCRIPT_FORM = re.compile(r'\b(?:request|application|form|issuance)\b',re.I)
REFERENCE = re.compile(r'\b(?:request|application|form|payment|fee|checklist|requirements?|mentions?|mentioning|notes?|email|template|status|interview|meeting)\b',re.I)


def transcript_fields(body):
    # Only inspect the opening block. Applications may include a full transcript later.
    head = '\n'.join(line.strip() for line in body[:1800].splitlines() if line.strip())
    compact = re.sub(r'\s+','',head[:700].lower())
    if re.search(r'name:|rollno|studentid|registrationno',compact) and re.search(r'issuanceof(?:academic)?transcript|transcriptrequestform|applicationfor(?:academic)?transcript|requestfor(?:academic)?transcript|transcriptapplicationform',compact):
        return {'document_type':'Transcript request form'}
    title = re.search(r'(?im)^(?:(?:unofficial|official|academic|student|university)\s*)*transcripts?(?:\s*of\s*records)?$',head)
    if not title or title.start()>400 or head[:title.start()].count('\n')>9:
        return {}
    if re.search(r'applicationform|transcriptrequest|requestfortranscript|applicationfortranscript|checklist',compact):
        return {}
    student = re.search(r"(?im)^(?:student\s*)?name[ \t]*[:.-]?[ \t]*\n?[ \t]*([\w ,.'’-]{2,80})$",head)
    academic = re.search(r'academicsection|university|institute|college|rollno|studentid|registrationno|semester|credits?|cgpa|gpa|grades?|course',compact)
    if not academic or not (student or re.search(r'credits?|semester|gpa|grades?',compact)):
        return {}
    fields = {'document_type':'Academic transcript'}
    if student:
        fields['student_key'] = ''.join(student[1].lower().split())
    return fields
