"""Construct the four groups and observable input features used by v1.15."""

import re

import numpy as np
import torch


_WORD = re.compile(r"\w+(?:'\w+)?")
_NEG = set("never not no neither nor cannot n't without".split())
_STOP = set((
    "a about above an are as at be been by can could did do does for from had has have he her "
    "his i in is it may must of on or shall she should that the their they this to was were "
    "what when where which who will with would"
).split())
_HINT = set((
    "is are was were be have has had do did does can could should would will may must shall might "
    "am ate became began bought built cut came chose drove fell gave got heard held hit knew "
    "kept left let lost made met paid put ran read said saw sent set sold spoke stood took "
    "told thought went won wrote say go buy give make hold find come know need think see tell "
    "sell speak win take get allow require prohibit use disclose"
).split()) | _NEG
_EVENT = re.compile(r"\b([A-Z][a-z]+) (?:has|had) (not )?(been )?([a-z]+) (by )?([A-Z][a-z]+)\b")
ALIGNED = {"scope", "event", "nli"}
TASKS = ALIGNED | {"rel", "contract", "sci", "rams", "musique", "support"}
NLI = ("entailment", "neutral", "contradiction")
RAMS = tuple((
    "artifact artifactmoney attacker ballot beneficiary candidate communicator crashobject crime "
    "damager damagerdestroyer deceased defendant demonstrator destination destroyer detainee "
    "driverpassenger employee executioner extraditer fireexplosionobject founder giver "
    "governmentbody gpe granter hidingplace injurer inspectedentity inspector instrument "
    "investigator jailer judgecourt killer law manufacturer money monitor monitoredentity "
    "observedentity observer origin otherparticipant participant passenger place placeofemployment "
    "preventer prosecutor recipient rejecternullifier result retreater spy surrenderer target "
    "territoryorfacility transporter vehicle victim violator voter yielder"
).split())


def _words(s):
    return _WORD.findall(s.casefold())


def _content(s):
    return set(_words(s)) - _STOP


def _predicate(words):
    for i, word in enumerate(words):
        w = word.casefold()
        if w in _HINT or w.endswith(("n't", "ed", "ing", "ize")):
            return i
    return min(len(words) - 1, max(1, len(words) // 3)) if words else 0


def sentence_pair(premise, hypothesis):
    """Choose three premise windows and one hypothesis window before tokenization."""
    a, b = _WORD.findall(premise), _WORD.findall(hypothesis)
    i, j = _predicate(a), _predicate(b)
    spans = [a[max(0, i - 4):i] or a[:2], a[i:i + 4], a[i + 1:i + 7] or a[-2:],
             b[max(0, j - 2):j + 5]]
    return premise, hypothesis, [" ".join(s) for s in spans]


def events(premise, hypothesis, site=None):
    """Normalize the controlled grammar. Supply the site only for the scope task."""
    def parse(text):
        result = []
        for a, neg, passive, verb, by, b in _EVENT.findall(text):
            if bool(by) != bool(passive):
                raise ValueError("Invalid voice in event")
            if passive:
                a, b = b, a
            result.append(" ".join([a] + (["not"] if neg else []) + [verb, b]))
        return result

    p, h = parse(premise), parse(hypothesis)
    if len(h) != 1 or len(p) != (3 if site is None else 2):
        raise ValueError("Unexpected number of events")
    return premise, hypothesis, p + h + ([] if site is None else [site])


def contract(document, hypothesis):
    """Rank overlapping 48-word windows by hypothesis term coverage."""
    chunks = []
    for sentence in re.split(r"(?<=[.!?;])\s+|\n+", document):
        words = sentence.split()
        chunks.extend(" ".join(words[i:i + 48]) for i in range(0, len(words), 40))
    query = _content(hypothesis)
    best = sorted(chunks, key=lambda chunk: -len(_content(chunk) & query))[:3]
    return sentence_pair(" ... ".join(best), hypothesis)


def scirex(words, spans):
    """First mentions in Material, Method, Task, Metric order. Ends are exclusive."""
    if len(spans) != 4 or not all(0 <= i < j <= len(words) for i, j in spans):
        raise ValueError("Supply four valid half-open spans")
    entities = [" ".join(words[i:j]) for i, j in spans]
    text = " ... ".join(" ".join(words[max(0, i - 6):j + 6]) for i, j in sorted(spans))
    return text, " ; ".join(entities), entities


def rams(words, trigger, argument):
    """Use inclusive RAMS offsets into the flattened sentence list."""
    s, e = trigger
    a, b = argument
    if not (0 <= s <= e < len(words) and 0 <= a <= b < len(words)):
        raise ValueError("Invalid RAMS offsets")
    trg, arg = " ".join(words[s:e + 1]), " ".join(words[a:b + 1])
    order = "before" if b < s else "after" if a > e else "overlap"
    tc = " ".join(words[max(0, s - 10):e + 11])
    ac = " ".join(words[max(0, a - 8):b + 9])
    if max(e, b) - min(s, a) < 42:
        text = " ".join(words[max(0, min(s, a) - 7):max(e, b) + 8])
    else:
        text = " ... ".join([ac, tc] if b < s else [tc, ac])
    return text, " ; ".join([trg, order, arg]), [trg, arg, tc, order + " " + ac]


def musique(paragraphs, question):
    """Select up to four candidate paragraphs from MuSiQue-Full."""
    query = _content(question)

    def rank(item):
        title, body = item["title"], item["paragraph_text"]
        score = len(query & _content(title + " " + body)) + 2 * len(query & _content(title))
        return -score, title, body

    spans = [p["title"] + " . " + " ".join(p["paragraph_text"].split()[:17])
             for p in sorted(paragraphs, key=rank)[:4]]
    return " ... ".join(spans), question, (spans + [""] * 4)[:4]


def support(paragraph, question):
    title, body = paragraph["title"], paragraph["paragraph_text"]
    w = body.split()
    return title + " . " + body, question, [title, " ".join(w[:10]), " ".join(w[10:20]), question]


def _role(task, left, right, spans):
    a, b = set(_words(left)), _words(right)
    query = set(b)
    fields = [_words(s) for s in spans]
    rows = []
    for j, words in enumerate(fields):
        w = set(words)
        size = max(1, len(w))
        neg = bool(w & _NEG)
        order = 0
        if words and words[-1] in query:
            order = 1 if words[0] in query and b.index(words[0]) < b.index(words[-1]) else -1
        overlap = len(w & query) / size
        hit = overlap
        first = [1 - 2 * neg, 2 * overlap - 1, order]
        if task == "rel":
            if len(words) != 4 or not set(words[1:]) <= {"high", "low"}:
                raise ValueError("Each field needs its name and three high/low readings")
            first = [1 if t == "high" else -1 for t in words[1:]]
            hit = float(j < 2 or words[0] in query)
        if task == "scope":
            order = 1 if words[0] == fields[2][0] else -1
            hit = float(order > 0)
        rows.append(first + [hit, order, overlap, len(w & a) / size, neg, bool(query & _NEG),
                             "by" in w, min(1, len(words) / 8), len(w & set(fields[(j + 1) % 4])) / size,
                             *np.eye(4)[j]])
    return np.asarray(rows, np.float32)


def _observations(task, left, right, spans):
    if task not in ALIGNED:
        return np.zeros((4, 16), np.float32)
    a, b = _words(left), _words(right)
    u, v = set(a), set(b)
    x, z = u - _STOP, v - _STOP

    def coverage(i, j):
        return len(i & j) / max(1, len(j))

    def neg(words):
        return any(w in _NEG or w.endswith("n't") for w in words)

    bigrams = coverage(set(zip(a, a[1:])), set(zip(b, b[1:])))
    num_diff = {t for t in a if t.isnumeric()} != {t for t in b if t.isnumeric()}
    shared = [len(u & v) / max(1, len(u | v)), coverage(x, z), coverage(z, x), bigrams,
              neg(a), neg(b), num_diff, len(b) / max(1, len(a) + len(b))]
    anchor = _words(spans[2 if task == "scope" else 3])
    rows = []
    for s in spans:
        w = _words(s) or ["_"]
        match = [w[0] == anchor[0], w[-1] == anchor[-1], w[0] == anchor[-1], w[-1] == anchor[0],
                 w[-2:-1] == anchor[-2:-1], neg(w), neg(anchor),
                 coverage(set(w) - _STOP, set(anchor) - _STOP)] if anchor else [0] * 8
        rows.append(shared + match)
    return np.asarray(rows, np.float32)


def _cut(ids, limit):
    if len(ids) <= limit or limit <= 1:
        return ids[:limit]
    return ids[:(limit + 1) // 2] + ids[-(limit // 2):]


def prepare(tokenizer, task, left, right, spans):
    """Return unbatched token IDs, groups, role fields and observations."""
    if task not in TASKS or len(spans) != 4:
        raise ValueError("Expected a text task and four spans")

    def ids(s):
        return tokenizer.encode(s, add_special_tokens=False).ids

    roles = [_cut(ids(" " + s), 8) or [3] for s in spans]
    l, r = ids(left), ids(right)
    cap = 112 - 8 - sum(map(len, roles))
    nr = min(len(r), max(cap - len(l), cap // 3))
    seq = [0] + _cut(l, cap - nr) + [2, 2] + _cut(r, nr) + [2]
    groups = [0] * len(seq)
    for j, part in enumerate(roles, 1):
        seq.extend(part + [2])
        groups.extend([j] * len(part) + [0])
    pad = 112 - len(seq)
    return (np.asarray(seq + [1] * pad), np.asarray(groups + [0] * pad),
            _role(task, left, right, spans), _observations(task, left, right, spans))


def batch(tokenizer, task, examples, device="cpu"):
    """Stack (left, right, four spans) triples for shoa.backbone.encode."""
    rows = [prepare(tokenizer, task, *item) for item in examples]
    if not rows:
        raise ValueError("An empty batch has no examples")
    return tuple(torch.as_tensor(np.stack(column), device=device) for column in zip(*rows))
