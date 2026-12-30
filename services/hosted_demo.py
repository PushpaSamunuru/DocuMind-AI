"""Resource-bounded, extractive hosted demo for the small free Render plan.

Uses real lexical retrieval (BM25 + sparse TF-IDF cosine RRF), actual
page-cited passages, and a per-session bounded cache. No external AI API,
pretrained semantic embeddings, pgvector, Redis, or LLM runs in this mode.
"""
from collections import Counter, OrderedDict
import json
from io import BytesIO
from math import log, sqrt
from pathlib import Path
import re

import fitz

from services.citations import ABSTENTION, audit_answer, citation_label
from services.hybrid_store import reciprocal_rank_fusion
from services.retrieval_types import SearchResult

STOP = set("""a an the is are was were be been being it its what which when where
who why how do does did can could should would may might will shall must i you
your my we our their they this that these those of on for in at with and or to
from as by per any about me us all has have had much many more most tell find
please show according document documents pdf
required requires information mentions mentioned""".split())


# A small, explicitly lexical normalization map for common question wording.
# These are term equivalents, not semantic-model scores or canned answers.
ALIASES = {
    "authorize": "approval", "authorization": "approval", "approve": "approval",
    "approved": "approval", "allowed": "approval", "allow": "approval",
    "trip": "travel", "journey": "travel", "least": "minimum",
    "length": "character", "notification": "report", "notify": "report",
    "escalate": "report", "escalated": "report", "period": "duration",
}


def words(text):
    result = []
    for word in re.findall(r"[a-z0-9]+", text.casefold()):
        if word in STOP or len(word) < 2:
            continue
        # Simple plural normalization (not a pretrained language model).
        if word.endswith("ies") and len(word) > 4:
            word = word[:-3] + "y"
        elif word.endswith("s") and len(word) > 3 and not word.endswith("ss"):
            word = word[:-1]
        result.append(ALIASES.get(word, word))
    return result


class HostedDemoStore:
    """Real sparse retrieval, with only corpus-local in-memory state."""
    def __init__(self):
        self.chunks = []
        self.counts = []
        self.df = Counter()
        self.lengths = []
        self.avg_length = 1
        self.cache = OrderedDict()
        self.last_cache_hit = False

    def build(self, chunks):
        self.chunks = list(chunks)
        self.counts = [Counter(words(c.text)) for c in chunks]
        self.df = Counter(w for counts in self.counts for w in counts)
        self.lengths = [sum(c.values()) for c in self.counts]
        self.avg_length = sum(self.lengths) / max(1, len(self.lengths)) or 1
        self.cache.clear()
        self.last_cache_hit = False

    def search(self, query, top_k=20):
        key = (query.casefold().strip(), int(top_k))
        self.last_cache_hit = key in self.cache
        if self.last_cache_hit:
            self.cache.move_to_end(key)
            return list(self.cache[key])
        terms = Counter(words(query))
        n = len(self.chunks)
        bm25, cosine = [], []
        if terms:
            def idf(w):
                return log(1 + (n - self.df[w] + .5) / (self.df[w] + .5))
            qvec = {w: (1 + log(count)) * idf(w) for w, count in terms.items()}
            qnorm = sqrt(sum(v*v for v in qvec.values())) or 1
            for i, counts in enumerate(self.counts):
                common = counts.keys() & terms.keys()
                if not common:
                    continue
                raw = sum(idf(w) * counts[w] * 2.2 /
                          (counts[w] + 1.2*(.25 + .75*self.lengths[i]/self.avg_length))
                          for w in common)
                dvec = {w: (1 + log(count))*idf(w) for w, count in counts.items()}
                dnorm = sqrt(sum(v*v for v in dvec.values())) or 1
                similarity = sum(qvec[w]*dvec[w] for w in common)/(qnorm*dnorm)
                bm25.append((i, raw))
                cosine.append((i, similarity))
        rankings = [
            [i for i, _ in sorted(scores, key=lambda item: (-item[1], item[0]))]
            for scores in (bm25, cosine)
        ]
        ranked = reciprocal_rank_fusion(rankings)
        results = [SearchResult(self.chunks[i], score) for i, score in ranked[:max(0, top_k)]]
        self.cache[key] = tuple(results)
        self.cache.move_to_end(key)
        if len(self.cache) > 32:
            self.cache.popitem(last=False)
        return results


class HostedEvidenceEngine:
    """Return actual source snippets, rather than pretending to generate text."""
    def __init__(self):
        self.last_reranker = "query-term coverage (lexical)"
        self.last_audit = None

    def rerank_results(self, question, search_results, top_n=6):
        q = set(words(question))
        return sorted(search_results,
                      key=lambda r: (-len(q & set(words(r.chunk.text))), -r.score))[:top_n]

    def context_results(self, results):
        return results

    def stream_answer(self, question, search_results, conversation_history=None):
        terms = set(words(question))
        ranked = []
        for rank, result in enumerate(search_results):
            for sentence in re.split(r"(?<=[.!?])\s+|\n+", result.chunk.text):
                sentence = sentence.strip()
                match = len(terms & set(words(sentence)))
                if match >= min(2, len(terms)) and match > 0 and len(sentence) >= 12:
                    ranked.append((match, rank, sentence, result))
        ranked.sort(key=lambda item: (-item[0], item[1], item[2]))
        selected = []
        covered = set()
        # Prefer evidence that covers previously uncovered parts of a query.
        for match, rank, sentence, result in ranked:
            label = citation_label(result)
            relevant = terms & set(words(sentence))
            if not selected or relevant - covered:
                selected.append((sentence, result, label))
                covered |= relevant
            if len(selected) == 3:
                break
        if not selected:
            answer = ABSTENTION
        else:
            answer = "\n".join(f"- {sentence.rstrip('.!?')} {label}."
                               for sentence, _, label in selected)
        self.last_audit = audit_answer(answer, [citation_label(r) for r in search_results])
        if not self.last_audit.valid:
            answer = ABSTENTION
        yield answer


class SampleUpload(BytesIO):
    def __init__(self, filename, content):
        super().__init__(content)
        self.name = filename


def sample_uploads():
    """Produce genuine, safe sample PDFs from the repository synthetic dataset."""
    dataset_path = Path(__file__).resolve().parents[1] / "evaluation" / "dataset.json"
    data = json.loads(dataset_path.read_text())
    documents = {}
    for row in data["chunks"]:
        documents.setdefault(row["document_name"], []).append(row)
    out = []
    for filename, pages in sorted(documents.items()):
        with fitz.open() as pdf:
            for row in sorted(pages, key=lambda item: item["page_number"]):
                page = pdf.new_page()
                remaining = page.insert_textbox(fitz.Rect(60, 72, page.rect.width-60,
                    page.rect.height-72), row["text"], fontsize=12, fontname="helv")
                if remaining < 0:
                    raise ValueError("Sample PDF text did not fit")
            out.append(SampleUpload(filename, pdf.tobytes()))
    return out


def validate_hosted_uploads(files):
    """Keep lightweight public-demo workload bounded before extraction."""
    if len(files) > 6:
        raise ValueError("Hosted demo supports up to 6 PDFs at a time.")
    if sum(len(data) for _, data in files) > 10 * 1024 * 1024:
        raise ValueError("Hosted demo supports up to 10 MB of PDFs per session.")
    total = 0
    for filename, data in files:
        if not data:
            raise ValueError(f"{filename} is empty.")
        with fitz.open(stream=data, filetype="pdf") as pdf:
            if pdf.needs_pass:
                raise ValueError("Password-protected PDFs are not supported.")
            total += pdf.page_count
        if total > 60:
            raise ValueError("Hosted demo supports up to 60 total pages.")
