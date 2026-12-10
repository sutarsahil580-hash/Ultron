"""Transcript assembly and targeted Kokoro pronunciation overrides.

Transport events and idle timers are not grammatical boundaries. The segmenter
only releases a sentence, a complete punctuated clause, or a conservative
subject/verb conjunction boundary. It never cuts just because N characters or
four words have arrived. Original text order and whitespace are retained.
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path
import re


class SpeechSegmenter:
    ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "a.m", "p.m", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec"}
    DANGLING = {"a", "an", "the", "this", "that", "these", "those", "my", "your", "our", "their", "his", "her", "its", "of", "for", "to", "with", "in", "on", "at", "by", "from", "and", "or", "but", "because", "if", "when", "which", "who", "as", "than", "is", "are", "am", "was", "were", "be", "been", "being", "will", "would", "shall", "should", "can", "could", "may", "might", "must", "have", "has", "had", "not", "very", "quite", "more", "most", "expected"}
    FINITE = re.compile(r"\b(?:am|is|are|was|were|will|would|can|could|should|have|has|had|does|do|did|remains?|works?|operates?|needs?|costs?|means?|seems?|takes?|provides?|supports?)\b", re.I)
    CONJUNCTION = re.compile(r"\s+(?:and|but|so|because|while)\s+(?:I|we|you|they|he|she|it|this|that|the\s+\w+)\s+(?:am|is|are|was|were|will|would|can|could|should|have|has|do|does)\b", re.I)

    def __init__(self, first_chars=72, phrase_chars=160, min_words=4):
        self.first_chars, self.phrase_chars, self.min_words = first_chars, phrase_chars, min_words
        self.reset()

    def reset(self):
        self.buffer = ""
        self.emitted = False
        self.ready_sources = []
        self._sources = deque()
        self._received = self._consumed = 0

    def _sentence_end(self, text, i):
        char = text[i]
        if char != ".":
            return True
        before, after = text[:i], text[i+1:]
        if i and text[i-1].isdigit() and (not after or after[0].isdigit()):
            return False
        token = re.search(r"([\w.]+)$", before)
        token = token.group(1) if token else ""
        if token.lower() in self.ABBREVIATIONS or re.fullmatch(r"(?:[A-Za-z]\.)*[A-Za-z]", token):
            return False
        return not after or after[0].isspace() or after[0] in '\"\u201d\u2019\')]}!?.'

    def _complete_clause(self, text):
        words = re.findall(r"[\w']+", text)
        return (len(words) >= self.min_words and words[-1].lower() not in self.DANGLING
                and bool(self.FINITE.search(text)))

    def _cut(self, cut):
        result = self.buffer[:cut].strip()
        # A new event can reveal punctuation in older text without contributing
        # any words to that phrase. Attribute its last non-space character to
        # the event that actually supplied it, not to the latest receive event.
        last_character = self._consumed+len(self.buffer[:cut].rstrip())
        source = next((source for end, source in self._sources if end >= last_character), None)
        self.ready_sources.append(source)
        self._consumed += cut
        while self._sources and self._sources[0][0] <= self._consumed:
            self._sources.popleft()
        self.buffer = self.buffer[cut:]
        self.emitted = True
        return result

    def feed(self, delta, *, source=None):
        self.buffer += delta
        self._received += len(delta)
        self._sources.append((self._received, source))
        return self.ready()

    def ready(self, *, idle=False):
        out = []
        self.ready_sources = []
        while self.buffer:
            cut = None
            for match in re.finditer(r"[.!?\u2026\u3002\uff01\uff1f\u061f]+", self.buffer):
                if match.end() == len(self.buffer) and not idle:
                    continue  # brief lookahead for ellipses/closing quotes
                if self._sentence_end(self.buffer, match.start()):
                    cut = match.end()
                    while cut < len(self.buffer) and self.buffer[cut] in '\"\u201d\u2019\')]}':
                        cut += 1
                    break
            if cut is None:
                threshold = self.phrase_chars if self.emitted else self.first_chars
                for match in re.finditer(r"[,;:\u2014]", self.buffer):
                    i = match.start()
                    # Keep numbers, times and dates intact, even when a chunk
                    # stops immediately after their punctuation.
                    if i and self.buffer[i-1].isdigit():
                        continue
                    prefix = self.buffer[:i+1]
                    if (len(prefix) >= threshold or idle or match.end() < len(self.buffer)) and self._complete_clause(prefix):
                        cut = i+1
                        break
                if cut is None and len(self.buffer) >= threshold:
                    for match in self.CONJUNCTION.finditer(self.buffer):
                        if self._complete_clause(self.buffer[:match.start()]):
                            cut = match.start()
                            break
            if cut is None:
                break
            piece = self._cut(cut)
            if piece:
                out.append(piece)
        return out

    def flush(self):
        self.ready_sources = []
        emitted = self.emitted
        tail = self._cut(len(self.buffer))
        self.emitted = emitted
        return [tail] if tail else []


class Pronunciations:
    """Whole-word/phrase matches using Misaki's documented link syntax.

    Only explicitly configured expressions change the TTS input. The original
    Gemini text is retained for logs/visemes; numbers/dates use native Misaki
    normalization. No global phonetic or respelling rewrite is performed.
    """
    def __init__(self, path=None):
        self.path = Path(path) if path else Path(__file__).resolve().parents[1]/"config/kokoro_pronunciation.json"
        self.overrides = {}
        if self.path.exists():
            cfg = json.loads(self.path.read_text(encoding="utf-8"))
            if cfg.get("enabled", True):
                values = cfg.get("overrides", {})
                if not isinstance(values, dict):
                    raise ValueError("Pronunciation overrides must be an object")
                for word, phonemes in values.items():
                    if (not isinstance(word, str) or not word.strip() or any(c in word for c in "[]\n")
                            or not isinstance(phonemes, str) or not phonemes.strip()
                            or any(c in phonemes for c in "[]()/\n")):
                        raise ValueError("Pronunciation overrides need a word/phrase and a bare Misaki phoneme string")
                self.overrides = values
        self.pattern = re.compile(r"(?<!\w)(?:"+"|".join(re.escape(k) for k in sorted(self.overrides, key=len, reverse=True))+r")(?!\w)", re.I) if self.overrides else None
        self.folded = {k.casefold(): v for k, v in self.overrides.items()}

    def apply(self, text):
        if self.pattern is None:
            return text
        return self.pattern.sub(lambda m: f"[{m.group()}](/{self.folded[m.group().casefold()]}/)", text)
