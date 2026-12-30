pub const D: usize = 384;
pub fn pack(tokens: &[f32]) -> [i8; D] {
    assert!(!tokens.is_empty() && tokens.len() % D == 0);
    let mut sum = [0f32; D];
    for row in tokens.chunks_exact(D) {
        for (s, x) in sum.iter_mut().zip(row) {
            *s += x
        }
    }
    // Peak scaling cancels the common divisor in mean pooling.
    let peak = sum.iter().fold(1e-9f32, |a, x| a.max(x.abs()));
    sum.map(|x| (127. * x / peak).round() as i8)
}
pub fn cosine(a: &[i8], b: &[i8]) -> f32 {
    let (mut dot, mut x, mut y) = (0i32, 0i32, 0i32);
    for (&l, &r) in a.iter().zip(b) {
        let (l, r) = (l as i32, r as i32);
        dot += l * r;
        x += l * l;
        y += r * r
    }
    dot as f32 / (x as f32 * y as f32).sqrt().max(1.)
}
pub fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect()
}
fn near<T: PartialEq>(a: &[T], b: &[T]) -> bool {
    if a.len() > b.len() {
        return near(b, a);
    }
    if b.len() - a.len() > 1 {
        return false;
    }
    let n = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    if a.len() != b.len() {
        return a[n..] == b[n + 1..];
    }
    n == a.len()
        || a[n + 1..] == b[n + 1..]
        || (n + 1 < a.len() && a[n] == b[n + 1] && a[n + 1] == b[n] && a[n + 2..] == b[n + 2..])
}
/// Match a word's beginning. Only alphabetic inputs of at least four characters
/// may contain one insertion, deletion, substitution or adjacent transposition.
pub fn prefix_cost(input: &str, word: &str) -> Option<u8> {
    if word.starts_with(input) {
        return Some(0);
    }
    let q = input.chars().collect::<Vec<_>>();
    if q.len() < 4 || q.len() > 64 || !q.iter().all(|c| c.is_alphabetic()) {
        return None;
    }
    let w = word.chars().take(q.len() + 1).collect::<Vec<_>>();
    for n in [q.len(), q.len() + 1, q.len() - 1] {
        if n <= w.len() && near(&q, &w[..n]) {
            return Some(1);
        }
    }
    None
}
pub fn complete_cost(input: &str, word: &str) -> Option<u8> {
    if input == word {
        return Some(0);
    }
    if input.chars().count() >= 4
        && input.chars().all(char::is_alphabetic)
        && word.chars().all(char::is_alphabetic)
        && near(
            &input.chars().collect::<Vec<_>>(),
            &word.chars().collect::<Vec<_>>(),
        )
    {
        Some(1)
    } else {
        None
    }
}
const ORD: [&str; 12] = [
    "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
    "eleventh", "twelfth",
];
fn number(s: &str) -> Option<usize> {
    ORD.iter().position(|v| *v == s).map(|n| n + 1).or_else(|| {
        s.trim_end_matches(|c: char| c.is_ascii_alphabetic())
            .parse()
            .ok()
            .filter(|n| (1..=12).contains(n))
    })
}
pub fn fields(tokens: &[String]) -> (Option<usize>, bool) {
    let mut sem = None;
    let mut grade = false;
    for pair in tokens.windows(2) {
        let (a, b) = (pair[0].as_str(), pair[1].as_str());
        if matches!(a, "sem" | "semester") {
            sem = number(b).or(sem)
        }
        if matches!(b, "sem" | "semester") {
            sem = number(a).or(sem)
        }
        grade |= matches!(
            (a, b),
            ("grade", "card") | ("mark", "sheet") | ("marks", "sheet")
        );
    }
    for t in tokens {
        grade |= matches!(t.as_str(), "gradecard" | "marksheet");
        if let Some(v) = t.strip_suffix("sem") {
            sem = number(v).or(sem)
        }
    }
    (sem, grade)
}
pub fn role(body: &str, name: &str) -> (Option<usize>, &'static str) {
    let head = body
        .lines()
        .filter(|s| !s.trim().is_empty())
        .take(10)
        .map(|s| s.trim().to_lowercase())
        .collect::<Vec<_>>();
    let h = head.join(" ");
    let (sem, g) = fields(&words(body));
    let (ns, ng) = fields(&words(name));
    let title = head.iter().any(|s| {
        matches!(
            s.as_str(),
            "academic transcript"
                | "transcript"
                | "official transcript"
                | "transcript of records"
                | "university transcript"
        )
    });
    if h.contains("transcript")
        && (h.contains("request form") || h.contains("application for transcript"))
    {
        return (sem, "Transcript request form");
    }
    if title
        && ["semester", "credit", "gpa", "student id", "course"]
            .iter()
            .any(|s| body.to_lowercase().contains(*s))
    {
        return (sem, "Academic transcript");
    }
    if g || ng || h.contains("sgpa") {
        return (sem.or(ns), "Grade card");
    }
    (sem, "")
}
pub struct Query {
    pub semantic: String,
    pub terms: Vec<String>,
    pub sem: Option<usize>,
    pub kind: &'static str,
}
impl Query {
    pub fn new(q: &str, vocab: &std::collections::HashSet<String>) -> Self {
        let mut w = words(q);
        for s in &mut w {
            if (4..=24).contains(&s.len())
                && s.bytes().all(|b| b.is_ascii_alphabetic())
                && !vocab.contains(s)
                && !ORD.contains(&s.as_str())
                && !matches!(
                    s.as_str(),
                    "without"
                        | "never"
                        | "cancelled"
                        | "rejected"
                        | "please"
                        | "show"
                        | "find"
                        | "send"
                        | "file"
                        | "that"
                )
            {
                let mut matches = vocab
                    .iter()
                    .filter(|v| v.is_ascii() && near(s.as_bytes(), v.as_bytes()));
                if let Some(v) = matches.next() {
                    if matches.next().is_none() {
                        *s = v.clone()
                    }
                }
            }
        }
        let semantic = w.join(" ");
        let (sem, grade) = fields(&w);
        let has = |s: &str| w.iter().any(|t| t == s);
        let kind = if has("transcript") || has("transcripts") {
            if has("request") || has("form") || has("application") {
                "Transcript request form"
            } else {
                "Academic transcript"
            }
        } else if grade || sem.is_some() && (has("marks") || has("results")) {
            "Grade card"
        } else {
            ""
        };
        w.retain(|s| {
            !matches!(
                s.as_str(),
                "i" | "you"
                    | "can"
                    | "could"
                    | "me"
                    | "my"
                    | "the"
                    | "a"
                    | "of"
                    | "in"
                    | "for"
                    | "and"
                    | "please"
                    | "find"
                    | "show"
                    | "send"
                    | "file"
                    | "that"
                    | "document"
                    | "from"
            ) && !(sem.is_some() && (matches!(s.as_str(), "sem" | "semester") || number(s) == sem))
                && !(kind == "Grade card"
                    && matches!(
                        s.as_str(),
                        "grade"
                            | "card"
                            | "marks"
                            | "results"
                            | "marksheet"
                            | "mark"
                            | "sheet"
                            | "gradecard"
                    ))
                && !(kind.contains("transcript") || kind.contains("Transcript"))
                    .then_some(matches!(
                        s.as_str(),
                        "official"
                            | "academic"
                            | "transcript"
                            | "transcripts"
                            | "request"
                            | "form"
                            | "application"
                    ))
                    .unwrap_or(false)
        });
        Self {
            semantic,
            terms: w,
            sem,
            kind,
        }
    }
    pub fn rank(
        &self,
        sem: Option<usize>,
        kind: &str,
        exact: bool,
        numbers: bool,
        score: f32,
        min: f32,
    ) -> Option<&'static str> {
        if !numbers {
            return None;
        }
        if self.sem.is_some() || !self.kind.is_empty() {
            return (exact
                && (self.sem.is_none() || self.sem == sem)
                && (self.kind.is_empty() || self.kind == kind))
                .then_some("Academic fields");
        }
        if self.terms.is_empty() {
            return None;
        }
        if exact {
            return Some("All terms");
        }
        (score >= min).then_some("Semantic")
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fuzzy_prefixes() {
        assert_eq!(prefix_cost("invo", "invoice"), Some(0));
        assert_eq!(prefix_cost("invoc", "invoice"), Some(1));
        assert_eq!(prefix_cost("prfu", "prufnummer"), Some(1));
        assert_eq!(prefix_cost("prüf", "prüfnummer"), Some(0));
        assert_eq!(prefix_cost("xyz", "invoice"), None);
        assert_eq!(prefix_cost("8125", "8124"), None);
        assert_eq!(complete_cost("akansah", "akansha"), Some(1));
        assert_eq!(complete_cost("akan", "akansha"), None);
    }
    #[test]
    fn pooled() {
        let mut x = [0.; D * 2];
        x[0] = 1.;
        x[D + 1] = 1.;
        let v = pack(&x);
        assert_eq!(v[1], 127);
        assert_eq!(cosine(&v, &v), 1.);
        assert_eq!(cosine(&v, &[0; D]), 0.)
    }
    #[test]
    fn academic() {
        let q = Query::new("find alex fifth sem grade card", &Default::default());
        assert_eq!(q.terms, ["alex"]);
        assert_eq!(q.sem, Some(5));
        assert!(q
            .rank(Some(4), "Grade card", true, true, 1., 0.68)
            .is_none());
        assert_eq!(role("Grade Card", "5sem_gc.pdf"), (Some(5), "Grade card"))
    }
    #[test]
    fn transcript() {
        let q = Query::new("alex transcript", &Default::default());
        assert!(q.rank(None, "", true, true, 1., 0.68).is_none());
        assert_eq!(role("Academic transcript\nCredits 12", "x").1, q.kind)
    }
    #[test]
    fn typo() {
        let q = Query::new("invocie", &["invoice".to_string()].into());
        assert_eq!(q.terms, ["invoice"]);
        assert!(q.rank(None, "", false, true, 0.67, 0.68).is_none());
        assert!(q.rank(None, "", false, false, 1., 0.68).is_none())
    }
}
