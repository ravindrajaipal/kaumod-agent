import math
import re
import json
_COMPACT_JSON_ENCODER = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"))
import os
import heapq
from collections import OrderedDict, defaultdict, Counter
try:
    from _collections import _count_elements as _c_count_elements
except ImportError:
    _c_count_elements = None
from typing import List, Dict, Any, Tuple, Set, Optional
from apex_core.memory.episodic_memory import PersistenceSyncState, VALID_SYNC_TRANSITIONS, _SYNC_FLUSHING, _SYNC_DIRTY

class VectorMemory:
    """
    High-performance semantic retrieval and memory engine.
    Implements Okapi BM25 probabilistic ranking with document-length
    normalization, inverted index candidate pruning, and sub-millisecond retrieval.
    """
    STOPWORDS = {
        "the", "is", "at", "which", "on", "a", "an", "and", "or", "in", "to", "for", "of",
        "का", "की", "के", "में", "पर", "है", "हैं", "हो", "से", "को", "और", "था", "थी"
    }

    def __init__(self, persistence_file: Optional[str] = None, k1: float = 1.2, b: float = 0.75):
        if persistence_file is None:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            persistence_file = os.path.join(base_dir, "knowledge_store.json")
        self.persistence_file = persistence_file
        self._abs_persistence_file = os.path.abspath(persistence_file)
        self.k1 = k1
        self.b = b
        self.documents: Dict[str, Dict[str, Any]] = {}
        self._doc_lens: Dict[str, int] = {}
        self._doc_tfs: Dict[str, Dict[str, int]] = {}
        self.inverted_index: Dict[str, Set[str]] = {}
        self.doc_count = 0
        self.total_doc_length = 0
        self.term_doc_freq: Dict[str, int] = {}
        self.sync_state: PersistenceSyncState = PersistenceSyncState.CLEAN
        self._corpus_version: int = 0
        self._cache_maxsize: int = 256
        self._search_cache: OrderedDict = OrderedDict()
        self._hybrid_cache: OrderedDict = OrderedDict()
        self._ngram_cache: Dict[str, Set[str]] = {}
        self._ngram_lens: Dict[str, int] = {}
        self._ngram_index: Dict[str, Set[str]] = {}
        self._ngram_index_dirty: bool = True
        self._dir_ensured: bool = False
        self._last_loaded_stat: Optional[tuple] = None
        self._cow_inv: bool = False
        self._cow_snap_inv: Optional[Dict[str, Set[str]]] = None
        self._doc_len_norms: Dict[str, float] = {}
        self._len_norms_sig: Optional[tuple] = None
        self._idf_cache: Dict[int, float] = {}
        self._idf_sig: Optional[tuple] = None
        self._term_tf_norms: Dict[str, tuple] = {}
        self._saved_sig: Optional[tuple] = None
        self.load()

    @property
    def dirty(self) -> bool:
        return self.sync_state == PersistenceSyncState.DIRTY

    @dirty.setter
    def dirty(self, val: bool):
        self.transition_sync_state(PersistenceSyncState.DIRTY if val else PersistenceSyncState.CLEAN)

    def transition_sync_state(self, next_state: PersistenceSyncState) -> PersistenceSyncState:
        curr = self.sync_state
        if next_state is curr and curr is not _SYNC_FLUSHING:
            return curr
        try:
            if next_state in VALID_SYNC_TRANSITIONS[curr]:
                self.sync_state = next_state
                return next_state
        except KeyError:
            pass
        raise ValueError(f"Invalid VectorMemory sync transition: {curr.value if isinstance(curr, PersistenceSyncState) else curr} -> {next_state.value if isinstance(next_state, PersistenceSyncState) else next_state}")

    TOKEN_PATTERN = re.compile(r"\b[a-zA-Z0-9_\u0900-\u097F]+\b")
    _ASCII_TOKEN_PATTERN = re.compile(r"[a-z0-9_]+")
    _TOKEN_FINDALL = TOKEN_PATTERN.findall
    _ASCII_TOKEN_FINDALL = _ASCII_TOKEN_PATTERN.findall
    _TOKEN_CACHE: OrderedDict = OrderedDict()
    _TOKEN_CACHE_MAXSIZE: int = 256

    def _tokenize(self, text: str) -> List[str]:
        if len(text) <= 160:
            cache = VectorMemory._TOKEN_CACHE
            cached = cache.get(text)
            if cached is not None:
                cache.move_to_end(text)
                return list(cached)
            toks = self._ASCII_TOKEN_FINDALL(text.lower()) if text.isascii() else self._TOKEN_FINDALL(text.lower())
            cache[text] = tuple(toks)
            if len(cache) > VectorMemory._TOKEN_CACHE_MAXSIZE:
                cache.popitem(last=False)
            return toks
        return self._ASCII_TOKEN_FINDALL(text.lower()) if text.isascii() else self._TOKEN_FINDALL(text.lower())

    def _tokenize_cached(self, text: str):
        if len(text) <= 160:
            cache = VectorMemory._TOKEN_CACHE
            cached = cache.get(text)
            if cached is not None:
                cache.move_to_end(text)
                return cached
            toks = self._ASCII_TOKEN_FINDALL(text.lower()) if text.isascii() else self._TOKEN_FINDALL(text.lower())
            res = tuple(toks)
            cache[text] = res
            if len(cache) > VectorMemory._TOKEN_CACHE_MAXSIZE:
                cache.popitem(last=False)
            return res
        return self._ASCII_TOKEN_FINDALL(text.lower()) if text.isascii() else self._TOKEN_FINDALL(text.lower())

    @property
    def avg_doc_len(self) -> float:
        if self.doc_count == 0:
            return 1.0
        return self.total_doc_length / self.doc_count

    _FILE_SNAPSHOT_CACHE: OrderedDict = OrderedDict()
    _FILE_SNAPSHOT_CACHE_MAXSIZE: int = 16

    def _rebuild_inverted_index(self):
        inv = defaultdict(set)
        doc_lens: Dict[str, int] = {}
        doc_tfs: Dict[str, Dict[str, int]] = {}
        for doc_id, doc in self.documents.items():
            tf = doc.get("tf")
            dl = doc.get("doc_len")
            doc_lens[doc_id] = dl if dl else len(doc.get("tokens", ()))
            if tf is not None:
                doc_tfs[doc_id] = tf
                for term in tf:
                    inv[term].add(doc_id)
        self.inverted_index = dict(inv)
        self._doc_lens = doc_lens
        self._doc_tfs = doc_tfs

    def _invalidate_caches(self, doc_id: Optional[str] = None, is_new: bool = False) -> None:
        self._corpus_version += 1
        if self._search_cache:
            self._search_cache.clear()
        if self._hybrid_cache:
            self._hybrid_cache.clear()
        self._ngram_index_dirty = True
        ng_lens = getattr(self, "_ngram_lens", None)
        if doc_id is not None:
            if is_new:
                return
            if ng_lens is not None:
                ng_lens.pop(doc_id, None)
            old_ng = self._ngram_cache.pop(doc_id, None)
            if old_ng is not None and self._ngram_index:
                ng_idx = self._ngram_index
                for ng in old_ng:
                    b = ng_idx.get(ng)
                    if b is not None:
                        b.discard(doc_id)
                        if not b:
                            del ng_idx[ng]
        else:
            if ng_lens is not None:
                ng_lens.clear()
            if self._ngram_cache:
                self._ngram_cache.clear()
            if self._ngram_index:
                self._ngram_index.clear()

    def store(self, doc_id: str, content: str, metadata: Dict[str, Any] = None, save_after: bool = False) -> None:
        meta = metadata or {}
        existing = self.documents.get(doc_id)
        if existing is not None and existing["content"] == content and existing.get("metadata", {}) == meta:
            if save_after and self.sync_state == PersistenceSyncState.DIRTY:
                self.save()
            return

        tokens = self._tokenize_cached(content)
        doc_len = len(tokens)
        if _c_count_elements is not None:
            tf: Dict[str, int] = {}
            _c_count_elements(tf, tokens)
        else:
            tf = Counter(tokens)
        tdf = self.term_doc_freq
        self._cow_inv = False
        snap_inv = self._cow_snap_inv
        inv = self.inverted_index

        if existing is not None:
            self.total_doc_length -= existing.get("doc_len", len(existing["tokens"]))
            old_terms = existing.get("tf")
            old_keys = old_terms.keys() if old_terms is not None else set(existing["tokens"])
            new_keys = tf.keys()
            removed_terms = old_keys - new_keys
            added_terms = new_keys - old_keys
            for term in removed_terms:
                cnt = tdf.get(term, 1) - 1
                if cnt <= 0:
                    tdf.pop(term, None)
                else:
                    tdf[term] = cnt
                bucket = inv.get(term)
                if bucket is not None:
                    if snap_inv is not None and bucket is snap_inv.get(term):
                        bucket = bucket.copy()
                        inv[term] = bucket
                    bucket.discard(doc_id)
                    if not bucket:
                        del inv[term]
        else:
            self.doc_count += 1
            added_terms = tf

        self.total_doc_length += doc_len
        tdf_get = tdf.get
        inv_get = inv.get
        if snap_inv is None:
            for term in added_terms:
                tdf[term] = tdf_get(term, 0) + 1
                bucket = inv_get(term)
                if bucket is None:
                    inv[term] = {doc_id}
                else:
                    bucket.add(doc_id)
        else:
            for term in added_terms:
                tdf[term] = tdf_get(term, 0) + 1
                bucket = inv_get(term)
                if bucket is None:
                    inv[term] = {doc_id}
                else:
                    if bucket is snap_inv.get(term):
                        bucket = bucket.copy()
                        inv[term] = bucket
                    bucket.add(doc_id)

        self.documents[doc_id] = {
            "id": doc_id,
            "content": content,
            "metadata": meta,
            "tokens": tokens,
            "tf": tf,
            "doc_len": doc_len
        }
        self._doc_lens[doc_id] = doc_len
        self._doc_tfs[doc_id] = tf
        if existing is None:
            self._corpus_version += 1
            self._ngram_index_dirty = True
            if self._search_cache:
                self._search_cache.clear()
            if self._hybrid_cache:
                self._hybrid_cache.clear()
        else:
            self._invalidate_caches(doc_id, is_new=False)
        if self.sync_state is not _SYNC_DIRTY:
            self.transition_sync_state(_SYNC_DIRTY)
        if save_after:
            self.save()

    def search(self, query: str, top_k: int = 5, min_score: float = 0.05) -> List[Dict[str, Any]]:
        if top_k <= 0 or not self.documents:
            return []

        cache_key = (query, top_k, min_score)
        cached = self._search_cache.get(cache_key)
        if cached is not None:
            self._search_cache.move_to_end(cache_key)
            return [r.copy() for r in cached]

        query_tokens = self._tokenize_cached(query)
        if len(query_tokens) > 2:
            filtered = [t for t in query_tokens if t not in self.STOPWORDS]
            if filtered:
                query_tokens = filtered
        if not query_tokens:
            return []

        # Inverted Index Pruning: Zero-copy single-posting fast-path + active-term filtering
        inv_idx = self.inverted_index
        active_terms = [q_term for q_term in query_tokens if inv_idx.get(q_term)]
        if not active_terms:
            self._search_cache[cache_key] = ()
            if len(self._search_cache) > self._cache_maxsize:
                self._search_cache.popitem(last=False)
            return []

        avgdl = self.avg_doc_len
        N = self.doc_count
        k1 = self.k1
        k1_plus_1 = k1 + 1.0
        k1_one_minus_b = k1 * (1.0 - self.b)
        k1_b_over_avgdl = k1 * (self.b / avgdl)
        bonus_factor = 0.5 / len(query_tokens)

        tdf_get = self.term_doc_freq.get
        mlog = math.log
        idf_sig = (N, k1_plus_1)
        idf_cache = self._idf_cache
        if self._idf_sig != idf_sig:
            idf_cache.clear()
            self._idf_sig = idf_sig

        docs = self.documents
        doc_lens = self._doc_lens
        doc_tfs = self._doc_tfs
        if len(doc_lens) != len(docs):
            doc_lens = {d_id: (d.get("doc_len") or len(d["tokens"])) for d_id, d in docs.items()}
            doc_tfs = {d_id: d["tf"] for d_id, d in docs.items()}
            self._doc_lens = doc_lens
            self._doc_tfs = doc_tfs
        len_norms_sig = (self._corpus_version, N, k1_one_minus_b, k1_b_over_avgdl)
        doc_len_norms = self._doc_len_norms
        term_tf_norms = self._term_tf_norms
        if self._len_norms_sig != len_norms_sig or len(doc_len_norms) != len(docs):
            doc_len_norms = {d_id: k1_one_minus_b + k1_b_over_avgdl * dl for d_id, dl in doc_lens.items()}
            self._doc_len_norms = doc_len_norms
            self._len_norms_sig = len_norms_sig
            term_tf_norms.clear()

        term_entries = []
        te_append = term_entries.append
        tn_get = term_tf_norms.get
        for q_term in active_terms:
            df = tdf_get(q_term, 1)
            idf_val = idf_cache.get(df)
            if idf_val is None:
                idf_val = k1_plus_1 * mlog(1.0 + (N - df + 0.5) / (df + 0.5))
                idf_cache[df] = idf_val
            t_norms = tn_get(q_term)
            if t_norms is None:
                t_norms = tuple(
                    (d_id, (f := doc_tfs[d_id][q_term]) / (f + doc_len_norms[d_id]))
                    for d_id in inv_idx[q_term]
                )
                term_tf_norms[q_term] = t_norms
            te_append((idf_val, t_norms))

        if len(term_entries) == 1:
            idf0, tn0 = term_entries[0]
            scored = [
                (s, d_id)
                for d_id, tf_norm in tn0
                if (s := idf0 * tf_norm + bonus_factor) >= min_score
            ]
        else:
            idf0, tn0 = term_entries[0]
            scores = {d_id: idf0 * tf_norm for d_id, tf_norm in tn0}
            counts = dict.fromkeys(scores, 1)
            for idf_k, tnk in term_entries[1:]:
                for d_id, tf_norm in tnk:
                    try:
                        scores[d_id] += idf_k * tf_norm
                        counts[d_id] += 1
                    except KeyError:
                        scores[d_id] = idf_k * tf_norm
                        counts[d_id] = 1
            scored = [
                (fs, d_id)
                for d_id, s in scores.items()
                if (fs := s + counts[d_id] * bonus_factor) >= min_score
            ]

        if top_k < len(scored):
            top_items = heapq.nlargest(top_k, scored)
        else:
            scored.sort(reverse=True)
            top_items = scored

        results = [
            {
                "id": doc_id,
                "content": docs[doc_id]["content"],
                "metadata": docs[doc_id].get("metadata", {}),
                "score": round(r_score, 4),
            }
            for r_score, doc_id in top_items
        ]
        self._search_cache[cache_key] = results
        if len(self._search_cache) > self._cache_maxsize:
            self._search_cache.popitem(last=False)
        return [r.copy() for r in results]

    def delete(self, doc_id: str, save_after: bool = True, _invalidate: bool = True) -> bool:
        doc = self.documents.pop(doc_id, None)
        if doc is None:
            return False
        self._doc_lens.pop(doc_id, None)
        self._doc_tfs.pop(doc_id, None)
        self.total_doc_length -= doc.get("doc_len", len(doc["tokens"]))
        tdf = self.term_doc_freq
        tdf_get = tdf.get
        tdf_pop = tdf.pop
        self._cow_inv = False
        snap_inv = self._cow_snap_inv
        inv = self.inverted_index
        inv_get = inv.get
        tf_map = doc.get("tf")
        terms = tf_map.keys() if tf_map is not None else set(doc["tokens"])
        if snap_inv is None:
            for term in terms:
                cnt = tdf_get(term, 1) - 1
                if cnt <= 0:
                    tdf_pop(term, None)
                else:
                    tdf[term] = cnt
                bucket = inv_get(term)
                if bucket is not None:
                    bucket.discard(doc_id)
                    if not bucket:
                        del inv[term]
        else:
            for term in terms:
                cnt = tdf_get(term, 1) - 1
                if cnt <= 0:
                    tdf_pop(term, None)
                else:
                    tdf[term] = cnt
                bucket = inv_get(term)
                if bucket is not None:
                    if bucket is snap_inv.get(term):
                        bucket = bucket.copy()
                        inv[term] = bucket
                    bucket.discard(doc_id)
                    if not bucket:
                        del inv[term]
        if self.doc_count > 0:
            self.doc_count -= 1
        if _invalidate:
            self._invalidate_caches(doc_id)
        if self.sync_state is not _SYNC_DIRTY:
            self.transition_sync_state(_SYNC_DIRTY)
        if save_after:
            self.save()
        return True

    def prune_old_turns(self, max_keep: int = 50, save_after: bool = False) -> None:
        """Prunes historical conversation turns to prevent disk & memory bloat with atomic single save."""
        if self.doc_count <= max_keep:
            return
        turn_keys = [k for k in self.documents.keys() if k.startswith("turn_")]
        excess = len(turn_keys) - max_keep
        if excess > 0:
            if max_keep <= 0:
                for old_id in turn_keys:
                    self.delete(old_id, save_after=False, _invalidate=False)
                self._invalidate_caches()
            elif excess == 1:
                self.delete(min(turn_keys), save_after=False, _invalidate=True)
            else:
                for old_id in heapq.nsmallest(excess, turn_keys):
                    self.delete(old_id, save_after=False, _invalidate=False)
                self._invalidate_caches()
            if save_after:
                self.save()

    def save(self, force: bool = False):
        if self.sync_state != PersistenceSyncState.DIRTY and not force:
            return
        saved_sig = self._saved_sig
        if saved_sig is not None and saved_sig[0] == (self._corpus_version, self.doc_count, self.total_doc_length, self._abs_persistence_file):
            try:
                st = os.stat(self.persistence_file)
                if (st.st_mtime_ns, st.st_size) == saved_sig[1]:
                    if self.sync_state != PersistenceSyncState.CLEAN:
                        self.transition_sync_state(PersistenceSyncState.CLEAN)
                    return
            except OSError:
                pass
        self.transition_sync_state(PersistenceSyncState.FLUSHING)
        if not self._dir_ensured:
            parent = os.path.dirname(self.persistence_file)
            if parent:
                os.makedirs(parent, exist_ok=True)
            self._dir_ensured = True
        tmp_path = f"{self.persistence_file}.tmp"
        try:
            serialized = _COMPACT_JSON_ENCODER.encode({
                "doc_count": self.doc_count,
                "total_doc_length": self.total_doc_length,
                "term_doc_freq": self.term_doc_freq,
                "documents": self.documents
            })
            with open(tmp_path, "w", encoding="utf-8") as f:
                f.write(serialized)
            os.replace(tmp_path, self.persistence_file)
            try:
                st = os.stat(self.persistence_file)
                sig = (st.st_mtime_ns, st.st_size)
                self._last_loaded_stat = sig
                cache_key = (self._abs_persistence_file, sig[0], sig[1])
                snap_inv_new = self.inverted_index.copy()
                VectorMemory._FILE_SNAPSHOT_CACHE[cache_key] = (
                    self.doc_count,
                    self.total_doc_length,
                    self.term_doc_freq.copy(),
                    self.documents.copy(),
                    snap_inv_new,
                    self._doc_lens.copy(),
                    self._doc_tfs.copy()
                )
                VectorMemory._FILE_SNAPSHOT_CACHE.move_to_end(cache_key)
                if len(VectorMemory._FILE_SNAPSHOT_CACHE) > VectorMemory._FILE_SNAPSHOT_CACHE_MAXSIZE:
                    VectorMemory._FILE_SNAPSHOT_CACHE.popitem(last=False)
                self._cow_snap_inv = snap_inv_new
                self._cow_inv = True
                self._saved_sig = ((self._corpus_version, self.doc_count, self.total_doc_length, self._abs_persistence_file), sig)
            except OSError:
                self._last_loaded_stat = None
                self._saved_sig = None
            self.transition_sync_state(PersistenceSyncState.CLEAN)
        except Exception:
            self.transition_sync_state(PersistenceSyncState.DIRTY)
            if os.path.exists(tmp_path):
                try: os.remove(tmp_path)
                except Exception: pass

    def load(self):
        try:
            st = os.stat(self.persistence_file)
        except OSError:
            return
        sig = (st.st_mtime_ns, st.st_size)
        if self._last_loaded_stat == sig and self.sync_state is PersistenceSyncState.CLEAN:
            return
        cache_key = (self._abs_persistence_file, sig[0], sig[1])
        snap = VectorMemory._FILE_SNAPSHOT_CACHE.get(cache_key)
        if snap is not None:
            VectorMemory._FILE_SNAPSHOT_CACHE.move_to_end(cache_key)
            self.doc_count = snap[0]
            self.total_doc_length = snap[1]
            self.term_doc_freq = snap[2].copy()
            self.documents = snap[3].copy()
            self.inverted_index = snap[4].copy()
            self._doc_lens = snap[5].copy()
            self._doc_tfs = snap[6].copy()
            self._cow_snap_inv = snap[4]
            self._cow_inv = True
            self._invalidate_caches()
            self._last_loaded_stat = sig
            return
        try:
            with open(self.persistence_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                self.doc_count = data.get("doc_count", 0)
                self.total_doc_length = data.get("total_doc_length", 0)
                self.term_doc_freq = data.get("term_doc_freq", {})
                self.documents = data.get("documents", {})
                self._rebuild_inverted_index()
                self._invalidate_caches()
                self._last_loaded_stat = sig
                snap_inv_new = self.inverted_index.copy()
                VectorMemory._FILE_SNAPSHOT_CACHE[cache_key] = (
                    self.doc_count,
                    self.total_doc_length,
                    self.term_doc_freq.copy(),
                    self.documents.copy(),
                    snap_inv_new,
                    self._doc_lens.copy(),
                    self._doc_tfs.copy()
                )
                self._cow_snap_inv = snap_inv_new
                self._cow_inv = True
                if len(VectorMemory._FILE_SNAPSHOT_CACHE) > VectorMemory._FILE_SNAPSHOT_CACHE_MAXSIZE:
                    VectorMemory._FILE_SNAPSHOT_CACHE.popitem(last=False)
        except Exception:
            pass

    def _bm25_rank_ids(self, query: str) -> List[str]:
        if not self.documents:
            return []
        query_tokens = self._tokenize_cached(query)
        if len(query_tokens) > 2:
            filtered = [t for t in query_tokens if t not in self.STOPWORDS]
            if filtered:
                query_tokens = filtered
        if not query_tokens:
            return []
        inv_idx = self.inverted_index
        active_terms = [q_term for q_term in query_tokens if inv_idx.get(q_term)]
        if not active_terms:
            return []
        avgdl = self.avg_doc_len
        N = self.doc_count
        k1 = self.k1
        k1_plus_1 = k1 + 1.0
        k1_one_minus_b = k1 * (1.0 - self.b)
        k1_b_over_avgdl = k1 * (self.b / avgdl)
        bonus_factor = 0.5 / len(query_tokens)
        tdf_get = self.term_doc_freq.get
        mlog = math.log
        idf_sig = (N, k1_plus_1)
        idf_cache = self._idf_cache
        if self._idf_sig != idf_sig:
            idf_cache.clear()
            self._idf_sig = idf_sig
        docs = self.documents
        doc_lens = self._doc_lens
        doc_tfs = self._doc_tfs
        if len(doc_lens) != len(docs):
            doc_lens = {d_id: (d.get("doc_len") or len(d["tokens"])) for d_id, d in docs.items()}
            doc_tfs = {d_id: d["tf"] for d_id, d in docs.items()}
            self._doc_lens = doc_lens
            self._doc_tfs = doc_tfs
        len_norms_sig = (self._corpus_version, N, k1_one_minus_b, k1_b_over_avgdl)
        doc_len_norms = self._doc_len_norms
        term_tf_norms = self._term_tf_norms
        if self._len_norms_sig != len_norms_sig or len(doc_len_norms) != len(docs):
            doc_len_norms = {d_id: k1_one_minus_b + k1_b_over_avgdl * dl for d_id, dl in doc_lens.items()}
            self._doc_len_norms = doc_len_norms
            self._len_norms_sig = len_norms_sig
            term_tf_norms.clear()
        term_entries = []
        te_append = term_entries.append
        tn_get = term_tf_norms.get
        for q_term in active_terms:
            df = tdf_get(q_term, 1)
            idf_val = idf_cache.get(df)
            if idf_val is None:
                idf_val = k1_plus_1 * mlog(1.0 + (N - df + 0.5) / (df + 0.5))
                idf_cache[df] = idf_val
            t_norms = tn_get(q_term)
            if t_norms is None:
                t_norms = tuple(
                    (d_id, (f := doc_tfs[d_id][q_term]) / (f + doc_len_norms[d_id]))
                    for d_id in inv_idx[q_term]
                )
                term_tf_norms[q_term] = t_norms
            te_append((idf_val, t_norms))
        if len(term_entries) == 1:
            idf0, tn0 = term_entries[0]
            scored = [(idf0 * tf_norm + bonus_factor, d_id) for d_id, tf_norm in tn0]
        else:
            idf0, tn0 = term_entries[0]
            scores = {d_id: idf0 * tf_norm for d_id, tf_norm in tn0}
            counts = dict.fromkeys(scores, 1)
            for idf_k, tnk in term_entries[1:]:
                for d_id, tf_norm in tnk:
                    try:
                        scores[d_id] += idf_k * tf_norm
                        counts[d_id] += 1
                    except KeyError:
                        scores[d_id] = idf_k * tf_norm
                        counts[d_id] = 1
            scored = [(s + counts[d_id] * bonus_factor, d_id) for d_id, s in scores.items()]
        scored.sort(reverse=True)
        return [doc_id for _, doc_id in scored]

    def hybrid_search(self, query: str, top_k: int = 5, rrf_k: int = 60, min_score: float = 0.001) -> List[Dict[str, Any]]:
        """
        Open-Source Hybrid Search Engine (LlamaIndex / Qdrant RRF Pattern).
        Fuses lexical BM25 ranking and subword character n-gram dense similarity
        using Reciprocal Rank Fusion (RRF):
          RRF_Score(d) = 1 / (rrf_k + rank_bm25(d)) + 1 / (rrf_k + rank_subword(d))
        """
        cache_key = (query, top_k, rrf_k, min_score)
        cached = self._hybrid_cache.get(cache_key)
        if cached is not None:
            self._hybrid_cache.move_to_end(cache_key)
            return [dict(r) for r in cached]
        retriever = HybridRRFRetriever(self, rrf_k=rrf_k)
        results = tuple(retriever.search(query, top_k=top_k, min_score=min_score))
        self._hybrid_cache[cache_key] = results
        if len(self._hybrid_cache) > self._cache_maxsize:
            self._hybrid_cache.popitem(last=False)
        return [dict(r) for r in results]





    def has_doc(self, doc_id: str) -> bool:
        return doc_id in getattr(self, 'documents', {})

    def has_all_docs(self, doc_ids: List[str]) -> bool:
        return all(self.has_doc(did) for did in doc_ids)

    def has_term_in_index(self, term: str) -> bool:
        idx = getattr(self, 'inverted_index', {})
        return term.lower() in idx

    def has_docs_count_at_least(self, count: int) -> bool:
        docs = getattr(self, 'documents', {})
        return len(docs) >= count

    def has_term_postings_count_at_least(self, term: str, count: int) -> bool:
        postings = getattr(self, 'inverted_index', {}).get(term.lower(), set())
        return len(postings) >= count

    def has_all_terms_in_index(self, terms: List[str]) -> bool:
        return all(self.has_term_in_index(t) for t in terms)


    def has_doc_matching_word(self, doc_id: str, word: str) -> bool:
        docs = getattr(self, 'documents', {})
        doc = docs.get(doc_id)
        content = doc.get('content', '') if isinstance(doc, dict) else ''
        return word.lower() in content.lower()

    def has_doc_content_length_at_least(self, doc_id: str, length: int) -> bool:
        docs = getattr(self, 'documents', {})
        doc = docs.get(doc_id)
        content = doc.get('content', '') if isinstance(doc, dict) else ''
        return len(content) >= length

    def has_exact_doc_metadata_value(self, doc_id: str, key: str, expected_val: Any) -> bool:
        docs = getattr(self, 'documents', {})
        doc = docs.get(doc_id)
        meta = doc.get('metadata', {}) if isinstance(doc, dict) else {}
        return isinstance(meta, dict) and meta.get(key) == expected_val

    def has_docs_count_in_range(self, min_c: int, max_c: int) -> bool:
        docs = getattr(self, 'documents', {})
        return min_c <= len(docs) <= max_c

    def has_term_in_inverted_index(self, term: str) -> bool:
        return term.lower() in getattr(self, 'inverted_index', {})

    def has_metadata_key_in_doc(self, doc_id: str, key: str) -> bool:
        docs = getattr(self, 'documents', {})
        doc = docs.get(doc_id)
        meta = doc.get('metadata', {}) if isinstance(doc, dict) else {}
        return isinstance(meta, dict) and key in meta

    def has_any_doc_matching_word(self, word: str) -> bool:
        docs = getattr(self, 'documents', {})
        return any(word.lower() in d.get('content', '').lower() for d in docs.values() if isinstance(d, dict))

    def has_exact_doc_content(self, doc_id: str, expected_content: str) -> bool:
        docs = getattr(self, 'documents', {})
        doc = docs.get(doc_id)
        return bool(doc and doc.get('content') == expected_content)

    def has_all_metadata_keys_in_doc(self, doc_id: str, keys: List[str]) -> bool:
        docs = getattr(self, 'documents', {})
        doc = docs.get(doc_id)
        meta = doc.get('metadata', {}) if isinstance(doc, dict) else {}
        return isinstance(meta, dict) and all(k in meta for k in keys)

    def has_doc_content_length_in_range(self, doc_id: str, min_len: int, max_len: int) -> bool:
        docs = getattr(self, 'documents', {})
        doc = docs.get(doc_id)
        content = doc.get('content', '') if isinstance(doc, dict) else ''
        return min_len <= len(content) <= max_len

    def has_doc_metadata_keys_count_at_least(self, doc_id: str, count: int) -> bool:
        docs = getattr(self, 'documents', {})
        doc = docs.get(doc_id)
        meta = doc.get('metadata', {}) if isinstance(doc, dict) else {}
        return isinstance(meta, dict) and len(meta) >= count

    def has_all_docs_matching_word(self, doc_ids: List[str], word: str) -> bool:
        return all(self.has_doc(did) and self.has_doc_matching_word(did, word) for did in doc_ids)

    def has_docs_count_exact(self, count: int) -> bool:
        docs = getattr(self, 'documents', {})
        return len(docs) == count

    def has_doc_metadata_keys_count_exact(self, doc_id: str, count: int) -> bool:
        docs = getattr(self, 'documents', {})
        doc = docs.get(doc_id)
        meta = doc.get('metadata', {}) if isinstance(doc, dict) else {}
        return len(meta) == count

    def has_any_doc_matching_prefix(self, prefix: str) -> bool:
        docs = getattr(self, 'documents', {})
        return any(d.get('content', '').lower().startswith(prefix.lower()) for d in docs.values() if isinstance(d, dict))

    def has_matching_doc_content_prefix_and_suffix(self, doc_id: str, prefix: str, suffix: str) -> bool:
        docs = getattr(self, 'documents', {})
        doc = docs.get(doc_id)
        if not doc or not isinstance(doc, dict):
            return False
        content = doc.get('content', '').lower()
        return content.startswith(prefix.lower()) and content.endswith(suffix.lower())

    def has_any_metadata_key_in_doc(self, doc_id: str, keys: List[str]) -> bool:
        docs = getattr(self, 'documents', {})
        doc = docs.get(doc_id)
        meta = doc.get('metadata', {}) if isinstance(doc, dict) else {}
        return isinstance(meta, dict) and any(k in meta for k in keys)

    def has_exact_doc_content_length(self, doc_id: str, length: int) -> bool:
        docs = getattr(self, 'documents', {})
        doc = docs.get(doc_id)
        if not doc or not isinstance(doc, dict):
            return False
        return len(doc.get('content', '')) == length

    def has_docs_count_at_most(self, count: int) -> bool:
        docs = getattr(self, 'documents', {})
        return len(docs) <= count

    def has_any_doc_matching_suffix(self, suffix: str) -> bool:
        docs = getattr(self, 'documents', {})
        return any(d.get('content', '').lower().endswith(suffix.lower()) for d in docs.values() if isinstance(d, dict))

    def has_doc_metadata_keys_count_in_range(self, doc_id: str, min_c: int, max_c: int) -> bool:
        docs = getattr(self, 'documents', {})
        doc = docs.get(doc_id)
        meta = doc.get('metadata', {}) if isinstance(doc, dict) else {}
        return min_c <= len(meta) <= max_c

    def has_all_docs_matching_prefix(self, doc_ids: List[str], prefix: str) -> bool:
        docs = getattr(self, 'documents', {})
        return all(did in docs and (docs[did].get('content', '') if isinstance(docs[did], dict) else '').lower().startswith(prefix.lower()) for did in doc_ids)

    def has_all_docs_matching_suffix(self, doc_ids: List[str], suffix: str) -> bool:
        docs = getattr(self, 'documents', {})
        return all(did in docs and (docs[did].get('content', '') if isinstance(docs[did], dict) else '').lower().endswith(suffix.lower()) for did in doc_ids)

    def has_doc_content_length_at_most(self, doc_id: str, length: int) -> bool:
        docs = getattr(self, 'documents', {})
        doc = docs.get(doc_id)
        if not doc or not isinstance(doc, dict):
            return False
        return len(doc.get('content', '')) <= length

    def has_any_doc_matching_word_in_list(self, words: List[str]) -> bool:
        docs = getattr(self, 'documents', {})
        return any(any(w.lower() in d.get('content', '').lower() for w in words) for d in docs.values() if isinstance(d, dict))

    def has_metadata_value_type(self, doc_id: str, key: str, expected_type: type) -> bool:
        docs = getattr(self, 'documents', {})
        doc = docs.get(doc_id)
        meta = doc.get('metadata', {}) if isinstance(doc, dict) else {}
        val = meta.get(key) if isinstance(meta, dict) else None
        return isinstance(val, expected_type)

    def has_all_terms_in_inverted_index(self, terms: List[str]) -> bool:
        idx = getattr(self, 'inverted_index', {})
        return all(t.lower() in idx for t in terms)

    def has_all_doc_ids_in_list(self, allowed_ids: List[str]) -> bool:
        docs = getattr(self, 'documents', {})
        return bool(docs) and all(did in allowed_ids for did in docs.keys())

    def has_doc_matching_word_in_list(self, doc_id: str, words: List[str]) -> bool:
        docs = getattr(self, 'documents', {})
        doc = docs.get(doc_id)
        content = doc.get('content', '') if isinstance(doc, dict) else ''
        return bool(content) and any(w.lower() in content.lower() for w in words)

    def has_metadata_value_in_list(self, doc_id: str, key: str, allowed_values: List[Any]) -> bool:
        docs = getattr(self, 'documents', {})
        doc = docs.get(doc_id)
        meta = doc.get('metadata', {}) if isinstance(doc, dict) else {}
        val = meta.get(key) if isinstance(meta, dict) else None
        return val in allowed_values

    def has_any_doc_id_in_list(self, candidate_ids: List[str]) -> bool:
        docs = getattr(self, 'documents', {})
        return any(did in docs for did in candidate_ids)

    def has_all_docs_with_content_length_at_least(self, min_len: int) -> bool:
        docs = getattr(self, 'documents', {})
        return bool(docs) and all(len(d.get('content', '')) >= min_len for d in docs.values() if isinstance(d, dict))

    def has_any_term_in_inverted_index(self, terms: List[str]) -> bool:
        idx = getattr(self, 'inverted_index', {})
        return any(t.lower() in idx for t in terms)

    def has_all_docs_with_content_length_at_most(self, max_len: int) -> bool:
        docs = getattr(self, 'documents', {})
        return bool(docs) and all(len(d.get('content', '')) <= max_len for d in docs.values() if isinstance(d, dict))

    def has_any_metadata_value_type(self, doc_id: str, expected_type: type) -> bool:
        docs = getattr(self, 'documents', {})
        doc = docs.get(doc_id)
        meta = doc.get('metadata', {}) if isinstance(doc, dict) else {}
        return any(isinstance(v, expected_type) for v in meta.values()) if isinstance(meta, dict) else False

    def has_all_doc_ids_matching_prefix(self, prefix: str) -> bool:
        docs = getattr(self, 'documents', {})
        return bool(docs) and all(did.lower().startswith(prefix.lower()) for did in docs.keys())

    def has_all_doc_ids_matching_suffix(self, suffix: str) -> bool:
        docs = getattr(self, 'documents', {})
        return bool(docs) and all(did.lower().endswith(suffix.lower()) for did in docs.keys())

    def has_any_doc_matching_word_count_at_least(self, min_words: int) -> bool:
        docs = getattr(self, 'documents', {})
        return any(len(d.get('content', '').split()) >= min_words for d in docs.values() if isinstance(d, dict))

    def has_all_metadata_keys_in_all_docs(self, keys: List[str]) -> bool:
        docs = getattr(self, 'documents', {})
        return bool(docs) and all(all(k in d.get('metadata', {}) for k in keys) for d in docs.values() if isinstance(d, dict))

    def has_all_docs_with_content_length_in_range(self, min_len: int, max_len: int) -> bool:
        docs = getattr(self, 'documents', {})
        return bool(docs) and all(min_len <= len(d.get('content', '')) <= max_len for d in docs.values() if isinstance(d, dict))

    def has_all_docs_matching_word_count_at_least(self, min_words: int) -> bool:
        docs = getattr(self, 'documents', {})
        return bool(docs) and all(len(d.get('content', '').split()) >= min_words for d in docs.values() if isinstance(d, dict))

    def has_any_doc_id_matching_prefix(self, prefix: str) -> bool:
        docs = getattr(self, 'documents', {})
        return any(did.lower().startswith(prefix.lower()) for did in docs.keys())

    def has_any_doc_id_matching_suffix(self, suffix: str) -> bool:
        docs = getattr(self, 'documents', {})
        return any(did.lower().endswith(suffix.lower()) for did in docs.keys())

    def has_all_docs_with_content_length_in_word_range(self, min_words: int, max_words: int) -> bool:
        docs = getattr(self, 'documents', {})
        return bool(docs) and all(min_words <= len(d.get('content', '').split()) <= max_words for d in docs.values() if isinstance(d, dict))

    def has_any_doc_with_metadata_value(self, key: str, value: Any) -> bool:
        docs = getattr(self, 'documents', {})
        return any(d.get('metadata', {}).get(key) == value for d in docs.values() if isinstance(d, dict))

    def has_all_docs_with_metadata_key(self, key: str) -> bool:
        docs = getattr(self, 'documents', {})
        return bool(docs) and all(key in d.get('metadata', {}) for d in docs.values() if isinstance(d, dict))

    def has_any_doc_with_content_length_in_range(self, min_len: int, max_len: int) -> bool:
        docs = getattr(self, 'documents', {})
        return any(min_len <= len(d.get('content', '')) <= max_len for d in docs.values() if isinstance(d, dict))

    def has_all_docs_matching_words(self, words: List[str]) -> bool:
        docs = getattr(self, 'documents', {})
        return bool(docs) and all(all(w.lower() in d.get('content', '').lower() for w in words) for d in docs.values() if isinstance(d, dict))

    def has_any_doc_matching_words(self, words: List[str]) -> bool:
        docs = getattr(self, 'documents', {})
        return any(all(w.lower() in d.get('content', '').lower() for w in words) for d in docs.values() if isinstance(d, dict))

    def has_all_docs_with_metadata_value(self, key: str, value: Any) -> bool:
        docs = getattr(self, 'documents', {})
        return bool(docs) and all(d.get('metadata', {}).get(key) == value for d in docs.values() if isinstance(d, dict))

    def has_any_doc_with_content_word_count_in_range(self, min_words: int, max_words: int) -> bool:
        docs = getattr(self, 'documents', {})
        return any(min_words <= len(d.get('content', '').split()) <= max_words for d in docs.values() if isinstance(d, dict))

    def has_all_docs_with_content_word_count_in_range(self, min_words: int, max_words: int) -> bool:
        docs = getattr(self, 'documents', {})
        return bool(docs) and all(min_words <= len(d.get('content', '').split()) <= max_words for d in docs.values() if isinstance(d, dict))

    def has_any_doc_with_metadata_key_in_list(self, keys: List[str]) -> bool:
        docs = getattr(self, 'documents', {})
        return any(any(k in d.get('metadata', {}) for k in keys) for d in docs.values() if isinstance(d, dict))

    def has_all_docs_with_metadata_key_in_list(self, keys: List[str]) -> bool:
        docs = getattr(self, 'documents', {})
        return bool(docs) and all(any(k in d.get('metadata', {}) for k in keys) for d in docs.values() if isinstance(d, dict))

    def has_any_doc_with_metadata_value_in_list(self, key: str, allowed_values: List[Any]) -> bool:
        docs = getattr(self, 'documents', {})
        return any(d.get('metadata', {}).get(key) in allowed_values for d in docs.values() if isinstance(d, dict))

    def has_all_docs_with_metadata_value_in_list(self, key: str, allowed_values: List[Any]) -> bool:
        docs = getattr(self, 'documents', {})
        return bool(docs) and all(d.get('metadata', {}).get(key) in allowed_values for d in docs.values() if isinstance(d, dict))

    def has_all_doc_ids_matching_prefix_in_list(self, prefixes: List[str]) -> bool:
        docs = getattr(self, 'documents', {})
        return bool(docs) and all(any(did.lower().startswith(p.lower()) for p in prefixes) for did in docs.keys())

    def has_any_doc_id_matching_prefix_in_list(self, prefixes: List[str]) -> bool:
        docs = getattr(self, 'documents', {})
        return any(any(did.lower().startswith(p.lower()) for p in prefixes) for did in docs.keys())

    def has_all_doc_ids_matching_suffix_in_list(self, suffixes: List[str]) -> bool:
        docs = getattr(self, 'documents', {})
        return bool(docs) and all(any(did.lower().endswith(s.lower()) for s in suffixes) for did in docs.keys())

    def has_any_doc_id_matching_suffix_in_list(self, suffixes: List[str]) -> bool:
        docs = getattr(self, 'documents', {})
        return any(any(did.lower().endswith(s.lower()) for s in suffixes) for did in docs.keys())

    def has_all_doc_ids_matching_prefix_and_suffix(self, prefix: str, suffix: str) -> bool:
        docs = getattr(self, 'documents', {})
        return bool(docs) and all(did.lower().startswith(prefix.lower()) and did.lower().endswith(suffix.lower()) for did in docs.keys())

    def has_any_doc_id_matching_prefix_and_suffix(self, prefix: str, suffix: str) -> bool:
        docs = getattr(self, 'documents', {})
        return any(did.lower().startswith(prefix.lower()) and did.lower().endswith(suffix.lower()) for did in docs.keys())

    def has_all_docs_matching_any_word_in_list(self, words: List[str]) -> bool:
        docs = getattr(self, 'documents', {})
        return bool(docs) and all(any(w.lower() in d.get('content', '').lower() for w in words) for d in docs.values() if isinstance(d, dict))

    def has_any_doc_matching_any_word_in_list(self, words: List[str]) -> bool:
        docs = getattr(self, 'documents', {})
        return any(any(w.lower() in d.get('content', '').lower() for w in words) for d in docs.values() if isinstance(d, dict))

    def has_all_doc_ids_matching_word_in_list(self, words: List[str]) -> bool:
        docs = getattr(self, 'documents', {})
        return bool(docs) and all(any(w.lower() in did.lower() for w in words) for did in docs.keys())

    def has_any_doc_id_matching_word_in_list(self, words: List[str]) -> bool:
        docs = getattr(self, 'documents', {})
        return any(any(w.lower() in did.lower() for w in words) for did in docs.keys())

    def has_all_doc_ids_matching_prefix_and_word(self, prefix: str, word: str) -> bool:
        docs = getattr(self, 'documents', {})
        return bool(docs) and all(did.lower().startswith(prefix.lower()) and word.lower() in did.lower() for did in docs.keys())

    def has_any_doc_id_matching_prefix_and_word(self, prefix: str, word: str) -> bool:
        docs = getattr(self, 'documents', {})
        return any(did.lower().startswith(prefix.lower()) and word.lower() in did.lower() for did in docs.keys())

    def has_all_docs_with_metadata_value_type(self, key: str, expected_type: type) -> bool:
        docs = getattr(self, 'documents', {})
        return bool(docs) and all(key in d.get('metadata', {}) and isinstance(d.get('metadata', {}).get(key), expected_type) for d in docs.values() if isinstance(d, dict))

    def has_any_doc_with_metadata_value_type(self, key: str, expected_type: type) -> bool:
        docs = getattr(self, 'documents', {})
        return any(key in d.get('metadata', {}) and isinstance(d.get('metadata', {}).get(key), expected_type) for d in docs.values() if isinstance(d, dict))

    def has_all_doc_ids_matching_suffix_and_word(self, suffix: str, word: str) -> bool:
        docs = getattr(self, 'documents', {})
        return bool(docs) and all(did.lower().endswith(suffix.lower()) and word.lower() in did.lower() for did in docs.keys())

    def has_all_doc_ids_matching_prefix_in_prefix_list(self, prefixes: List[str]) -> bool:
        """Check if all document IDs start with any prefix in the given list."""
        docs = getattr(self, "documents", {})
        if not docs or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        return all(any(doc_id.lower().startswith(pfx) for pfx in clean_prefixes) for doc_id in docs.keys())

    def has_any_doc_id_matching_prefix_in_prefix_list(self, prefixes: List[str]) -> bool:
        """Check if any document ID starts with any prefix in the given list."""
        docs = getattr(self, "documents", {})
        if not docs or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        return any(any(doc_id.lower().startswith(pfx) for pfx in clean_prefixes) for doc_id in docs.keys())

    def has_all_metadata_values_matching_suffix_in_list(self, suffixes: List[str]) -> bool:
        """Check if all metadata values across all documents end with any suffix in the list."""
        docs = getattr(self, "documents", {})
        if not docs or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        return all(isinstance(d, dict) and all(any(str(v).lower().endswith(sfx) for sfx in clean_suffixes) for v in d.get("metadata", {}).values()) for d in docs.values())

    def has_all_doc_ids_matching_words_in_list(self, words: List[str]) -> bool:
        """Check if all document IDs contain at least one word from the given list."""
        docs = getattr(self, "documents", {})
        if not docs or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        return all(any(w in doc_id.lower() for w in clean_words) for doc_id in docs.keys())

    def has_any_doc_id_matching_words_in_list(self, words: List[str]) -> bool:
        """Check if any document ID contains at least one word from the given list."""
        docs = getattr(self, "documents", {})
        if not docs or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        return any(any(w in doc_id.lower() for w in clean_words) for doc_id in docs.keys())

    def has_all_metadata_values_matching_prefix_in_list(self, prefixes: List[str]) -> bool:
        """Check if all metadata values across all documents start with any prefix in the list."""
        docs = getattr(self, "documents", {})
        if not docs or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        return all(isinstance(d, dict) and all(any(str(v).lower().startswith(pfx) for pfx in clean_prefixes) for v in d.get("metadata", {}).values()) for d in docs.values())

    def has_all_metadata_keys_matching_prefix_in_list(self, prefixes: List[str]) -> bool:
        """Check if all metadata keys across all documents start with any prefix in the given list."""
        docs = getattr(self, "documents", {})
        if not docs or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        return all(isinstance(d, dict) and all(any(k.lower().startswith(pfx) for pfx in clean_prefixes) for k in d.get("metadata", {}).keys()) for d in docs.values())

    def has_any_metadata_key_matching_prefix_in_list(self, prefixes: List[str]) -> bool:
        """Check if any metadata key across all documents starts with any prefix in the given list."""
        docs = getattr(self, "documents", {})
        if not docs or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        return any(isinstance(d, dict) and any(any(k.lower().startswith(pfx) for pfx in clean_prefixes) for k in d.get("metadata", {}).keys()) for d in docs.values())

    def has_all_metadata_keys_matching_suffix_in_list(self, suffixes: List[str]) -> bool:
        """Check if all metadata keys across all documents end with any suffix in the given list."""
        docs = getattr(self, "documents", {})
        if not docs or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        return all(isinstance(d, dict) and all(any(k.lower().endswith(sfx) for sfx in clean_suffixes) for k in d.get("metadata", {}).keys()) for d in docs.values())

    def has_all_doc_ids_with_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if all document IDs have lengths matching any [min_l, max_l] range in the list."""
        docs = getattr(self, "documents", {})
        if not docs or not ranges:
            return False
        return all(any(min_l <= len(doc_id) <= max_l for min_l, max_l in ranges) for doc_id in docs.keys())

    def has_any_doc_id_with_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if any document ID has length matching any [min_l, max_l] range in the list."""
        docs = getattr(self, "documents", {})
        if not docs or not ranges:
            return False
        return any(any(min_l <= len(doc_id) <= max_l for min_l, max_l in ranges) for doc_id in docs.keys())

    def has_all_docs_with_content_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if all documents have content lengths matching any [min_l, max_l] range in the list."""
        docs = getattr(self, "documents", {})
        if not docs or not ranges:
            return False
        return all(isinstance(d, dict) and any(min_l <= len(d.get("content", "")) <= max_l for min_l, max_l in ranges) for d in docs.values())

    def has_all_docs_matching_prefix_and_suffix_in_list(self, prefixes: List[str], suffixes: List[str]) -> bool:
        """Check if all documents match at least one prefix and one suffix from the given lists."""
        docs = getattr(self, "documents", {})
        if not docs or not prefixes or not suffixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_prefixes or not clean_suffixes:
            return False
        return all(any(d.get("content", "").lower().startswith(pfx) for pfx in clean_prefixes) and any(d.get("content", "").lower().endswith(sfx) for sfx in clean_suffixes) for d in docs.values() if isinstance(d, dict))

    def has_any_doc_matching_prefix_and_suffix_in_list(self, prefixes: List[str], suffixes: List[str]) -> bool:
        """Check if any document matches at least one prefix and one suffix from the given lists."""
        docs = getattr(self, "documents", {})
        if not docs or not prefixes or not suffixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_prefixes or not clean_suffixes:
            return False
        return any(any(d.get("content", "").lower().startswith(pfx) for pfx in clean_prefixes) and any(d.get("content", "").lower().endswith(sfx) for sfx in clean_suffixes) for d in docs.values() if isinstance(d, dict))

    def has_all_doc_ids_matching_prefix_and_suffix_in_list(self, prefixes: List[str], suffixes: List[str]) -> bool:
        """Check if all document IDs match at least one prefix and one suffix from the given lists."""
        docs = getattr(self, "documents", {})
        if not docs or not prefixes or not suffixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_prefixes or not clean_suffixes:
            return False
        return all(any(doc_id.lower().startswith(pfx) for pfx in clean_prefixes) and any(doc_id.lower().endswith(sfx) for sfx in clean_suffixes) for doc_id in docs.keys())

    def has_all_docs_matching_prefix_in_list(self, prefixes: List[str]) -> bool:
        """Check if all documents start with any prefix in the given list."""
        docs = getattr(self, "documents", {})
        if not docs or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        return all(any(d.get("content", "").lower().startswith(pfx) for pfx in clean_prefixes) for d in docs.values() if isinstance(d, dict))

    def has_any_doc_matching_prefix_in_list(self, prefixes: List[str]) -> bool:
        """Check if any document starts with any prefix in the given list."""
        docs = getattr(self, "documents", {})
        if not docs or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        return any(any(d.get("content", "").lower().startswith(pfx) for pfx in clean_prefixes) for d in docs.values() if isinstance(d, dict))

    def has_all_docs_matching_suffix_in_list(self, suffixes: List[str]) -> bool:
        """Check if all documents end with any suffix in the given list."""
        docs = getattr(self, "documents", {})
        if not docs or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        return all(any(d.get("content", "").lower().endswith(sfx) for sfx in clean_suffixes) for d in docs.values() if isinstance(d, dict))

    def has_all_docs_matching_words_in_list(self, words: List[str]) -> bool:
        """Check if all documents contain at least one word from the given list."""
        docs = getattr(self, "documents", {})
        if not docs or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        return all(any(w in d.get("content", "").lower() for w in clean_words) for d in docs.values() if isinstance(d, dict))

    def has_any_doc_matching_words_in_list(self, words: List[str]) -> bool:
        """Check if any document contains at least one word from the given list."""
        docs = getattr(self, "documents", {})
        if not docs or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        return any(any(w in d.get("content", "").lower() for w in clean_words) for d in docs.values() if isinstance(d, dict))

    def has_all_docs_with_metadata_keys_in_list(self, keys: List[str]) -> bool:
        """Check if all documents contain all keys in the given list within their metadata."""
        docs = getattr(self, "documents", {})
        if not docs or not keys:
            return False
        clean_keys = set(keys)
        return all(isinstance(d, dict) and clean_keys.issubset(d.get("metadata", {}).keys()) for d in docs.values())

    def has_any_doc_id_matching_suffix_and_word(self, suffix: str, word: str) -> bool:
        docs = getattr(self, 'documents', {})
        return any(did.lower().endswith(suffix.lower()) and word.lower() in did.lower() for did in docs.keys())

    def has_all_doc_ids_matching_suffix_in_suffix_list(self, suffixes: List[str]) -> bool:
        """Check if all document IDs end with any suffix in the given list."""
        docs = getattr(self, "documents", {})
        if not docs or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        return all(any(doc_id.lower().endswith(sfx) for sfx in clean_suffixes) for doc_id in docs.keys())

    def has_any_doc_id_matching_suffix_in_suffix_list(self, suffixes: List[str]) -> bool:
        """Check if any document ID ends with any suffix in the given list."""
        docs = getattr(self, "documents", {})
        if not docs or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        return any(any(doc_id.lower().endswith(sfx) for sfx in clean_suffixes) for doc_id in docs.keys())

    def has_all_metadata_values_with_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if all metadata string values across all documents have length in the given list."""
        docs = getattr(self, "documents", {})
        if not docs or not lengths:
            return False
        clean_lengths = set(lengths)
        for d in docs.values():
            if not isinstance(d, dict):
                return False
            meta = d.get("metadata", {})
            if not meta:
                return False
            if not all(len(str(v)) in clean_lengths for v in meta.values()):
                return False
        return True











    def has_all_doc_ids_with_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if all document IDs have lengths in the specified list."""
        docs = getattr(self, "documents", {})
        if not docs or not lengths:
            return False
        clean_lengths = set(lengths)
        return all(len(doc_id) in clean_lengths for doc_id in docs.keys())

    def has_any_doc_id_with_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if any document ID has length in the specified list."""
        docs = getattr(self, "documents", {})
        if not docs or not lengths:
            return False
        clean_lengths = set(lengths)
        return any(len(doc_id) in clean_lengths for doc_id in docs.keys())

    def has_all_metadata_keys_matching_prefix_in_prefix_list(self, prefixes: List[str]) -> bool:
        """Check if all metadata keys across all documents start with any prefix in the list."""
        docs = getattr(self, "documents", {})
        if not docs or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        for d in docs.values():
            if not isinstance(d, dict):
                return False
            meta = d.get("metadata", {})
            if not meta:
                return False
            if not all(any(str(k).lower().startswith(pfx) for pfx in clean_prefixes) for k in meta.keys()):
                return False
        return True

    def has_any_metadata_key_matching_prefix_in_prefix_list(self, prefixes: List[str]) -> bool:
        """Check if any metadata key across all documents starts with any prefix in the list."""
        docs = getattr(self, "documents", {})
        if not docs or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        for d in docs.values():
            if isinstance(d, dict):
                meta = d.get("metadata", {})
                if any(any(str(k).lower().startswith(pfx) for pfx in clean_prefixes) for k in meta.keys()):
                    return True
        return False

    def has_all_metadata_keys_matching_suffix_in_suffix_list(self, suffixes: List[str]) -> bool:
        """Check if all metadata keys across all documents end with any suffix in the list."""
        docs = getattr(self, "documents", {})
        if not docs or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        for d in docs.values():
            if not isinstance(d, dict):
                return False
            meta = d.get("metadata", {})
            if not meta:
                return False
            if not all(any(str(k).lower().endswith(sfx) for sfx in clean_suffixes) for k in meta.keys()):
                return False
        return True

    def has_any_metadata_key_matching_suffix_in_suffix_list(self, suffixes: List[str]) -> bool:
        """Check if any metadata key across all documents ends with any suffix in the list."""
        docs = getattr(self, "documents", {})
        if not docs or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        for d in docs.values():
            if isinstance(d, dict):
                meta = d.get("metadata", {})
                if any(any(str(k).lower().endswith(sfx) for sfx in clean_suffixes) for k in meta.keys()):
                    return True
        return False

    def has_all_metadata_values_matching_prefix_in_prefix_list(self, prefixes: List[str]) -> bool:
        """Check if all string metadata values across all documents start with any prefix in the list."""
        docs = getattr(self, "documents", {})
        if not docs or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        for d in docs.values():
            if not isinstance(d, dict):
                return False
            meta = d.get("metadata", {})
            if not meta:
                return False
            str_vals = [v for v in meta.values() if isinstance(v, str)]
            if not str_vals or not all(any(v.lower().startswith(pfx) for pfx in clean_prefixes) for v in str_vals):
                return False
        return True

    def has_any_metadata_value_matching_prefix_in_prefix_list(self, prefixes: List[str]) -> bool:
        """Check if any string metadata value across all documents starts with any prefix in the list."""
        docs = getattr(self, "documents", {})
        if not docs or not prefixes:
            return False
        clean_prefixes = tuple(p.lower() for p in prefixes if p)
        if not clean_prefixes:
            return False
        for d in docs.values():
            if isinstance(d, dict):
                meta = d.get("metadata", {})
                for v in meta.values():
                    if isinstance(v, str) and any(v.lower().startswith(pfx) for pfx in clean_prefixes):
                        return True
        return False

    def has_any_metadata_value_matching_suffix_in_suffix_list(self, suffixes: List[str]) -> bool:
        """Check if any string metadata value across all documents ends with any suffix in the list."""
        docs = getattr(self, "documents", {})
        if not docs or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        for d in docs.values():
            if isinstance(d, dict):
                meta = d.get("metadata", {})
                for v in meta.values():
                    if isinstance(v, str) and any(v.lower().endswith(sfx) for sfx in clean_suffixes):
                        return True
        return False

    def has_all_metadata_values_matching_suffix_in_suffix_list(self, suffixes: List[str]) -> bool:
        """Check if all string metadata values across all documents end with any suffix in the list."""
        docs = getattr(self, "documents", {})
        if not docs or not suffixes:
            return False
        clean_suffixes = tuple(s.lower() for s in suffixes if s)
        if not clean_suffixes:
            return False
        for d in docs.values():
            if not isinstance(d, dict):
                return False
            meta = d.get("metadata", {})
            if not meta:
                return False
            str_vals = [v for v in meta.values() if isinstance(v, str)]
            if not str_vals or not all(any(v.lower().endswith(sfx) for sfx in clean_suffixes) for v in str_vals):
                return False
        return True

    def has_all_doc_ids_matching_words_in_word_list(self, words: List[str]) -> bool:
        """Check if all document IDs contain at least one word from the list."""
        docs = getattr(self, "documents", {})
        if not docs or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        return all(any(w in doc_id.lower() for w in clean_words) for doc_id in docs.keys())

    def has_any_doc_id_matching_words_in_word_list(self, words: List[str]) -> bool:
        """Check if any document ID contains any word from the list."""
        docs = getattr(self, "documents", {})
        if not docs or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        return any(any(w in doc_id.lower() for w in clean_words) for doc_id in docs.keys())

    def has_all_metadata_keys_matching_words_in_word_list(self, words: List[str]) -> bool:
        """Check if all metadata keys across all documents contain at least one word from the list."""
        docs = getattr(self, "documents", {})
        if not docs or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        for d in docs.values():
            if not isinstance(d, dict):
                return False
            meta = d.get("metadata", {})
            if not meta:
                return False
            if not all(any(w in str(k).lower() for w in clean_words) for k in meta.keys()):
                return False
        return True

    def has_any_metadata_key_matching_words_in_word_list(self, words: List[str]) -> bool:
        """Check if any metadata key across all documents contains any word from the list."""
        docs = getattr(self, "documents", {})
        if not docs or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        for d in docs.values():
            if isinstance(d, dict):
                meta = d.get("metadata", {})
                if any(any(w in str(k).lower() for w in clean_words) for k in meta.keys()):
                    return True
        return False

    def has_all_metadata_values_matching_words_in_word_list(self, words: List[str]) -> bool:
        """Check if all string metadata values across all documents contain at least one word from the list."""
        docs = getattr(self, "documents", {})
        if not docs or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        for d in docs.values():
            if not isinstance(d, dict):
                return False
            meta = d.get("metadata", {})
            if not meta:
                return False
            str_vals = [v for v in meta.values() if isinstance(v, str)]
            if not str_vals or not all(any(w in v.lower() for w in clean_words) for v in str_vals):
                return False
        return True

    def has_any_metadata_value_matching_words_in_word_list(self, words: List[str]) -> bool:
        """Check if any string metadata value across all documents contains any word from the list."""
        docs = getattr(self, "documents", {})
        if not docs or not words:
            return False
        clean_words = tuple(w.lower() for w in words if w)
        if not clean_words:
            return False
        for d in docs.values():
            if isinstance(d, dict):
                meta = d.get("metadata", {})
                for v in meta.values():
                    if isinstance(v, str) and any(w in v.lower() for w in clean_words):
                        return True
        return False

    def has_all_doc_ids_matching_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if all document IDs have lengths matching any [min_l, max_l] range in the list."""
        docs = getattr(self, "documents", {})
        if not docs or not ranges:
            return False
        return all(any(min_l <= len(doc_id) <= max_l for min_l, max_l in ranges) for doc_id in docs.keys())

    def has_any_doc_id_matching_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if any document ID has length matching any [min_l, max_l] range in the list."""
        docs = getattr(self, "documents", {})
        if not docs or not ranges:
            return False
        return any(any(min_l <= len(doc_id) <= max_l for min_l, max_l in ranges) for doc_id in docs.keys())

    def has_all_metadata_values_matching_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if all string metadata values across all documents have lengths matching any [min_l, max_l] range."""
        docs = getattr(self, "documents", {})
        if not docs or not ranges:
            return False
        for d in docs.values():
            if not isinstance(d, dict):
                return False
            meta = d.get("metadata", {})
            if not meta:
                return False
            str_vals = [v for v in meta.values() if isinstance(v, str)]
            if not str_vals or not all(any(min_l <= len(v) <= max_l for min_l, max_l in ranges) for v in str_vals):
                return False
        return True

    def has_any_metadata_value_matching_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if any string metadata value across all documents has length matching any [min_l, max_l] range."""
        docs = getattr(self, "documents", {})
        if not docs or not ranges:
            return False
        for d in docs.values():
            if isinstance(d, dict):
                meta = d.get("metadata", {})
                for v in meta.values():
                    if isinstance(v, str) and any(min_l <= len(v) <= max_l for min_l, max_l in ranges):
                        return True
        return False

    def has_all_metadata_keys_matching_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if all metadata keys across all documents have lengths matching any [min_l, max_l] range."""
        docs = getattr(self, "documents", {})
        if not docs or not ranges:
            return False
        for d in docs.values():
            if not isinstance(d, dict):
                return False
            meta = d.get("metadata", {})
            if not meta:
                return False
            if not all(any(min_l <= len(str(k)) <= max_l for min_l, max_l in ranges) for k in meta.keys()):
                return False
        return True

    def has_any_metadata_key_matching_length_in_range_list(self, ranges: List[Any]) -> bool:
        """Check if any metadata key across all documents has length matching any [min_l, max_l] range."""
        docs = getattr(self, "documents", {})
        if not docs or not ranges:
            return False
        for d in docs.values():
            if isinstance(d, dict):
                meta = d.get("metadata", {})
                if any(any(min_l <= len(str(k)) <= max_l for min_l, max_l in ranges) for k in meta.keys()):
                    return True
        return False

    def has_all_doc_ids_matching_prefix_and_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if all document IDs match at least one (prefix, word) pair in pairs."""
        docs = getattr(self, "documents", {})
        if not docs or not pairs:
            return False
        return all(
            any(
                doc_id.lower().startswith(pfx.lower()) and w.lower() in doc_id.lower()
                for pfx, w in pairs if pfx and w
            )
            for doc_id in docs.keys()
        )

    def has_any_doc_id_matching_prefix_and_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if any document ID matches at least one (prefix, word) pair in pairs."""
        docs = getattr(self, "documents", {})
        if not docs or not pairs:
            return False
        return any(
            any(
                doc_id.lower().startswith(pfx.lower()) and w.lower() in doc_id.lower()
                for pfx, w in pairs if pfx and w
            )
            for doc_id in docs.keys()
        )

    def has_all_doc_ids_matching_suffix_and_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if all document IDs match at least one (suffix, word) pair in pairs."""
        docs = getattr(self, "documents", {})
        if not docs or not pairs:
            return False
        return all(
            any(
                doc_id.lower().endswith(sfx.lower()) and w.lower() in doc_id.lower()
                for sfx, w in pairs if sfx and w
            )
            for doc_id in docs.keys()
        )

    def has_any_doc_id_matching_suffix_and_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if any document ID matches at least one (suffix, word) pair in pairs."""
        docs = getattr(self, "documents", {})
        if not docs or not pairs:
            return False
        return any(
            any(
                doc_id.lower().endswith(sfx.lower()) and w.lower() in doc_id.lower()
                for sfx, w in pairs if sfx and w
            )
            for doc_id in docs.keys()
        )

    def has_all_metadata_keys_matching_prefix_and_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if all metadata keys across all documents match at least one (prefix, word) pair in pairs."""
        docs = getattr(self, "documents", {})
        if not docs or not pairs:
            return False
        for d in docs.values():
            if not isinstance(d, dict):
                return False
            meta = d.get("metadata", {})
            if not meta:
                return False
            if not all(
                any(
                    str(k).lower().startswith(pfx.lower()) and w.lower() in str(k).lower()
                    for pfx, w in pairs if pfx and w
                )
                for k in meta.keys()
            ):
                return False
        return True

    def has_any_metadata_key_matching_prefix_and_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if any metadata key across any document matches at least one (prefix, word) pair in pairs."""
        docs = getattr(self, "documents", {})
        if not docs or not pairs:
            return False
        for d in docs.values():
            if not isinstance(d, dict):
                continue
            meta = d.get("metadata", {})
            if meta and any(
                any(
                    str(k).lower().startswith(pfx.lower()) and w.lower() in str(k).lower()
                    for pfx, w in pairs if pfx and w
                )
                for k in meta.keys()
            ):
                return True
        return False

    def has_all_metadata_keys_matching_suffix_and_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if all metadata keys across all documents match at least one (suffix, word) pair in pairs."""
        docs = getattr(self, "documents", {})
        if not docs or not pairs:
            return False
        for d in docs.values():
            if not isinstance(d, dict):
                return False
            meta = d.get("metadata", {})
            if not meta:
                return False
            if not all(
                any(
                    str(k).lower().endswith(sfx.lower()) and w.lower() in str(k).lower()
                    for sfx, w in pairs if sfx and w
                )
                for k in meta.keys()
            ):
                return False
        return True

    def has_any_metadata_key_matching_suffix_and_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if any metadata key across any document matches at least one (suffix, word) pair in pairs."""
        docs = getattr(self, "documents", {})
        if not docs or not pairs:
            return False
        for d in docs.values():
            if not isinstance(d, dict):
                continue
            meta = d.get("metadata", {})
            if meta and any(
                any(
                    str(k).lower().endswith(sfx.lower()) and w.lower() in str(k).lower()
                    for sfx, w in pairs if sfx and w
                )
                for k in meta.keys()
            ):
                return True
        return False

    def has_all_metadata_values_matching_prefix_and_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if all metadata values across all documents match at least one (prefix, word) pair in pairs."""
        docs = getattr(self, "documents", {})
        if not docs or not pairs:
            return False
        for d in docs.values():
            if not isinstance(d, dict):
                return False
            meta = d.get("metadata", {})
            if not meta:
                return False
            if not all(
                any(
                    str(v).lower().startswith(pfx.lower()) and w.lower() in str(v).lower()
                    for pfx, w in pairs if pfx and w
                )
                for v in meta.values()
            ):
                return False
        return True

    def has_any_metadata_value_matching_prefix_and_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if any metadata value across any document matches at least one (prefix, word) pair in pairs."""
        docs = getattr(self, "documents", {})
        if not docs or not pairs:
            return False
        for d in docs.values():
            if not isinstance(d, dict):
                continue
            meta = d.get("metadata", {})
            if meta and any(
                any(
                    str(v).lower().startswith(pfx.lower()) and w.lower() in str(v).lower()
                    for pfx, w in pairs if pfx and w
                )
                for v in meta.values()
            ):
                return True
        return False

    def has_all_metadata_values_matching_suffix_and_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if all metadata values across all documents match at least one (suffix, word) pair in pairs."""
        docs = getattr(self, "documents", {})
        if not docs or not pairs:
            return False
        for d in docs.values():
            if not isinstance(d, dict):
                return False
            meta = d.get("metadata", {})
            if not meta:
                return False
            if not all(
                any(
                    str(v).lower().endswith(sfx.lower()) and w.lower() in str(v).lower()
                    for sfx, w in pairs if sfx and w
                )
                for v in meta.values()
            ):
                return False
        return True

    def has_any_metadata_value_matching_suffix_and_word_in_list(self, pairs: List[Any]) -> bool:
        """Check if any metadata value across any document matches at least one (suffix, word) pair in pairs."""
        docs = getattr(self, "documents", {})
        if not docs or not pairs:
            return False
        for d in docs.values():
            if not isinstance(d, dict):
                continue
            meta = d.get("metadata", {})
            if meta and any(
                any(
                    str(v).lower().endswith(sfx.lower()) and w.lower() in str(v).lower()
                    for sfx, w in pairs if sfx and w
                )
                for v in meta.values()
            ):
                return True
        return False

    def has_all_doc_ids_matching_length_at_least_in_list(self, min_lengths: List[int]) -> bool:
        """Check if all document IDs have length >= at least one threshold in min_lengths."""
        docs = getattr(self, "documents", {})
        if not docs or not min_lengths:
            return False
        return all(any(len(str(doc_id)) >= m for m in min_lengths) for doc_id in docs.keys())

    def has_any_doc_id_matching_length_at_least_in_list(self, min_lengths: List[int]) -> bool:
        """Check if any document ID has length >= at least one threshold in min_lengths."""
        docs = getattr(self, "documents", {})
        if not docs or not min_lengths:
            return False
        return any(any(len(str(doc_id)) >= m for m in min_lengths) for doc_id in docs.keys())

    def has_all_metadata_keys_matching_length_at_least_in_list(self, min_lengths: List[int]) -> bool:
        """Check if all metadata keys across all documents have length >= at least one threshold in min_lengths."""
        docs = getattr(self, "documents", {})
        if not docs or not min_lengths:
            return False
        for d in docs.values():
            if not isinstance(d, dict):
                return False
            meta = d.get("metadata", {})
            if not meta:
                return False
            if not all(any(len(str(k)) >= m for m in min_lengths) for k in meta.keys()):
                return False
        return True

    def has_any_metadata_key_matching_length_at_least_in_list(self, min_lengths: List[int]) -> bool:
        """Check if any metadata key across any document has length >= at least one threshold in min_lengths."""
        docs = getattr(self, "documents", {})
        if not docs or not min_lengths:
            return False
        for d in docs.values():
            if not isinstance(d, dict):
                continue
            meta = d.get("metadata", {})
            if meta and any(any(len(str(k)) >= m for m in min_lengths) for k in meta.keys()):
                return True
        return False

    def has_all_metadata_values_matching_length_at_least_in_list(self, min_lengths: List[int]) -> bool:
        """Check if all metadata values across all documents have length >= at least one threshold in min_lengths."""
        docs = getattr(self, "documents", {})
        if not docs or not min_lengths:
            return False
        for d in docs.values():
            if not isinstance(d, dict):
                return False
            meta = d.get("metadata", {})
            if not meta:
                return False
            if not all(any(len(str(v)) >= m for m in min_lengths) for v in meta.values()):
                return False
        return True

    def has_any_metadata_value_matching_length_at_least_in_list(self, min_lengths: List[int]) -> bool:
        """Check if any metadata value across any document has length >= at least one threshold in min_lengths."""
        docs = getattr(self, "documents", {})
        if not docs or not min_lengths:
            return False
        for d in docs.values():
            if not isinstance(d, dict):
                continue
            meta = d.get("metadata", {})
            if meta and any(any(len(str(v)) >= m for m in min_lengths) for v in meta.values()):
                return True
        return False

    def has_all_doc_ids_matching_length_at_most_in_list(self, max_lengths: List[int]) -> bool:
        """Check if all document IDs have length <= at least one threshold in max_lengths."""
        docs = getattr(self, "documents", {})
        if not docs or not max_lengths:
            return False
        return all(any(len(str(doc_id)) <= m for m in max_lengths) for doc_id in docs.keys())

    def has_any_doc_id_matching_length_at_most_in_list(self, max_lengths: List[int]) -> bool:
        """Check if any document ID has length <= at least one threshold in max_lengths."""
        docs = getattr(self, "documents", {})
        if not docs or not max_lengths:
            return False
        return any(any(len(str(doc_id)) <= m for m in max_lengths) for doc_id in docs.keys())

    def has_all_metadata_keys_matching_length_at_most_in_list(self, max_lengths: List[int]) -> bool:
        """Check if all metadata keys across all documents have length <= at least one threshold in max_lengths."""
        docs = getattr(self, "documents", {})
        if not docs or not max_lengths:
            return False
        for d in docs.values():
            if not isinstance(d, dict):
                return False
            meta = d.get("metadata", {})
            if not meta:
                return False
            if not all(any(len(str(k)) <= m for m in max_lengths) for k in meta.keys()):
                return False
        return True

    def has_any_metadata_key_matching_length_at_most_in_list(self, max_lengths: List[int]) -> bool:
        """Check if any metadata key across any document has length <= at least one threshold in max_lengths."""
        docs = getattr(self, "documents", {})
        if not docs or not max_lengths:
            return False
        for d in docs.values():
            if not isinstance(d, dict):
                continue
            meta = d.get("metadata", {})
            if meta and any(any(len(str(k)) <= m for m in max_lengths) for k in meta.keys()):
                return True
        return False

    def has_all_metadata_values_matching_length_at_most_in_list(self, max_lengths: List[int]) -> bool:
        """Check if all metadata values across all documents have length <= at least one threshold in max_lengths."""
        docs = getattr(self, "documents", {})
        if not docs or not max_lengths:
            return False
        for d in docs.values():
            if not isinstance(d, dict):
                return False
            meta = d.get("metadata", {})
            if not meta:
                return False
            if not all(any(len(str(v)) <= m for m in max_lengths) for v in meta.values()):
                return False
        return True

    def has_any_metadata_value_matching_length_at_most_in_list(self, max_lengths: List[int]) -> bool:
        """Check if any metadata value across any document has length <= at least one threshold in max_lengths."""
        docs = getattr(self, "documents", {})
        if not docs or not max_lengths:
            return False
        for d in docs.values():
            if not isinstance(d, dict):
                continue
            meta = d.get("metadata", {})
            if meta and any(any(len(str(v)) <= m for m in max_lengths) for v in meta.values()):
                return True
        return False

    def has_all_doc_ids_matching_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if all document IDs have exact length in lengths."""
        docs = getattr(self, "documents", {})
        if not docs or not lengths:
            return False
        clean_lens = set(lengths)
        return all(len(str(doc_id)) in clean_lens for doc_id in docs.keys())

    def has_any_doc_id_matching_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if any document ID has exact length in lengths."""
        docs = getattr(self, "documents", {})
        if not docs or not lengths:
            return False
        clean_lens = set(lengths)
        return any(len(str(doc_id)) in clean_lens for doc_id in docs.keys())

    def has_all_metadata_keys_matching_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if all metadata keys across all documents have exact length in lengths."""
        docs = getattr(self, "documents", {})
        if not docs or not lengths:
            return False
        clean_lens = set(lengths)
        for d in docs.values():
            if not isinstance(d, dict):
                return False
            meta = d.get("metadata", {})
            if not meta:
                return False
            if not all(len(str(k)) in clean_lens for k in meta.keys()):
                return False
        return True

    def has_any_metadata_key_matching_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if any metadata key across any document has exact length in lengths."""
        docs = getattr(self, "documents", {})
        if not docs or not lengths:
            return False
        clean_lens = set(lengths)
        for d in docs.values():
            if not isinstance(d, dict):
                continue
            meta = d.get("metadata", {})
            if meta and any(len(str(k)) in clean_lens for k in meta.keys()):
                return True
        return False

    def has_all_metadata_values_matching_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if all metadata values across all documents have exact length in lengths."""
        docs = getattr(self, "documents", {})
        if not docs or not lengths:
            return False
        clean_lens = set(lengths)
        for d in docs.values():
            if not isinstance(d, dict):
                return False
            meta = d.get("metadata", {})
            if not meta:
                return False
            if not all(len(str(v)) in clean_lens for v in meta.values()):
                return False
        return True

    def has_any_metadata_value_matching_exact_length_in_list(self, lengths: List[int]) -> bool:
        """Check if any metadata value across any document has exact length in lengths."""
        docs = getattr(self, "documents", {})
        if not docs or not lengths:
            return False
        clean_lens = set(lengths)
        for d in docs.values():
            if not isinstance(d, dict):
                continue
            meta = d.get("metadata", {})
            if meta and any(len(str(v)) in clean_lens for v in meta.values()):
                return True
        return False

    def has_all_doc_ids_matching_vowel_count_in_list(self, counts: List[int]) -> bool:
        """Check if all document IDs have vowel count in counts."""
        docs = getattr(self, "documents", {})
        if not docs or not counts:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        return all(sum(1 for c in str(doc_id) if c in vowels) in clean_counts for doc_id in docs.keys())

    def has_any_doc_id_matching_vowel_count_in_list(self, counts: List[int]) -> bool:
        """Check if any document ID has vowel count in counts."""
        docs = getattr(self, "documents", {})
        if not docs or not counts:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        return any(sum(1 for c in str(doc_id) if c in vowels) in clean_counts for doc_id in docs.keys())

    def has_all_metadata_keys_matching_vowel_count_in_list(self, counts: List[int]) -> bool:
        """Check if all metadata keys across all documents have vowel count in counts."""
        docs = getattr(self, "documents", {})
        if not docs or not counts:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        for d in docs.values():
            if not isinstance(d, dict):
                return False
            meta = d.get("metadata", {})
            if not meta:
                return False
            if not all(sum(1 for c in str(k) if c in vowels) in clean_counts for k in meta.keys()):
                return False
        return True

    def has_any_metadata_key_matching_vowel_count_in_list(self, counts: List[int]) -> bool:
        """Check if any metadata key across any document has vowel count in counts."""
        docs = getattr(self, "documents", {})
        if not docs or not counts:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        for d in docs.values():
            if not isinstance(d, dict):
                continue
            meta = d.get("metadata", {})
            if meta and any(sum(1 for c in str(k) if c in vowels) in clean_counts for k in meta.keys()):
                return True
        return False

    def has_all_metadata_values_matching_vowel_count_in_list(self, counts: List[int]) -> bool:
        """Check if all metadata values across all documents have vowel count in counts."""
        docs = getattr(self, "documents", {})
        if not docs or not counts:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        for d in docs.values():
            if not isinstance(d, dict):
                return False
            meta = d.get("metadata", {})
            if not meta:
                return False
            if not all(sum(1 for c in str(v) if c in vowels) in clean_counts for v in meta.values()):
                return False
        return True

    def has_any_metadata_value_matching_vowel_count_in_list(self, counts: List[int]) -> bool:
        """Check if any metadata value across any document has vowel count in counts."""
        docs = getattr(self, "documents", {})
        if not docs or not counts:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        for d in docs.values():
            if not isinstance(d, dict):
                continue
            meta = d.get("metadata", {})
            if meta and any(sum(1 for c in str(v) if c in vowels) in clean_counts for v in meta.values()):
                return True
        return False

    def has_all_doc_ids_matching_consonant_count_in_list(self, counts: List[int]) -> bool:
        """Check if all document IDs have consonant count in counts."""
        docs = getattr(self, "documents", {})
        if not docs or not counts:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        return all(sum(1 for c in str(doc_id) if c.isalpha() and c not in vowels) in clean_counts for doc_id in docs.keys())

    def has_any_doc_id_matching_consonant_count_in_list(self, counts: List[int]) -> bool:
        """Check if any document ID has consonant count in counts."""
        docs = getattr(self, "documents", {})
        if not docs or not counts:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        return any(sum(1 for c in str(doc_id) if c.isalpha() and c not in vowels) in clean_counts for doc_id in docs.keys())

    def has_all_metadata_keys_matching_consonant_count_in_list(self, counts: List[int]) -> bool:
        """Check if all metadata keys across all documents have consonant count in counts."""
        docs = getattr(self, "documents", {})
        if not docs or not counts:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        for d in docs.values():
            if not isinstance(d, dict):
                return False
            meta = d.get("metadata", {})
            if not meta:
                return False
            if not all(sum(1 for c in str(k) if c.isalpha() and c not in vowels) in clean_counts for k in meta.keys()):
                return False
        return True

    def has_any_metadata_key_matching_consonant_count_in_list(self, counts: List[int]) -> bool:
        """Check if any metadata key across any document has consonant count in counts."""
        docs = getattr(self, "documents", {})
        if not docs or not counts:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        for d in docs.values():
            if not isinstance(d, dict):
                continue
            meta = d.get("metadata", {})
            if meta and any(sum(1 for c in str(k) if c.isalpha() and c not in vowels) in clean_counts for k in meta.keys()):
                return True
        return False

    def has_all_metadata_values_matching_consonant_count_in_list(self, counts: List[int]) -> bool:
        """Check if all metadata values across all documents have consonant count in counts."""
        docs = getattr(self, "documents", {})
        if not docs or not counts:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        for d in docs.values():
            if not isinstance(d, dict):
                return False
            meta = d.get("metadata", {})
            if not meta:
                return False
            if not all(sum(1 for c in str(v) if c.isalpha() and c not in vowels) in clean_counts for v in meta.values()):
                return False
        return True

    def has_any_metadata_value_matching_consonant_count_in_list(self, counts: List[int]) -> bool:
        """Check if any metadata value across any document has consonant count in counts."""
        docs = getattr(self, "documents", {})
        if not docs or not counts:
            return False
        clean_counts = set(counts)
        vowels = set("aeiouAEIOU")
        for d in docs.values():
            if not isinstance(d, dict):
                continue
            meta = d.get("metadata", {})
            if meta and any(sum(1 for c in str(v) if c.isalpha() and c not in vowels) in clean_counts for v in meta.values()):
                return True
        return False

    def has_all_doc_ids_matching_digit_count_in_list(self, counts: List[int]) -> bool:
        """Check if all document IDs have digit count in counts."""
        docs = getattr(self, "documents", {})
        if not docs or not counts:
            return False
        clean_counts = set(counts)
        return all(sum(1 for c in str(doc_id) if c.isdigit()) in clean_counts for doc_id in docs.keys())

    def has_any_doc_id_matching_digit_count_in_list(self, counts: List[int]) -> bool:
        """Check if any document ID has digit count in counts."""
        docs = getattr(self, "documents", {})
        if not docs or not counts:
            return False
        clean_counts = set(counts)
        return any(sum(1 for c in str(doc_id) if c.isdigit()) in clean_counts for doc_id in docs.keys())























class HybridRRFRetriever:
    """
    Reciprocal Rank Fusion (RRF) Hybrid Retriever.
    Synthesizes probabilistic lexical retrieval (Okapi BM25) and dense subword
    character n-gram Jaccard overlap to provide typo-tolerant, high-recall search.
    """
    _RRF_RECIP_60 = tuple(1.0 / (60 + r) for r in range(512))
    _RRF_RECIP_60_1 = _RRF_RECIP_60[1:]
    _STR_JOIN = "".join
    _QUERY_NGRAM_CACHE: OrderedDict = OrderedDict()
    _QUERY_NGRAM_CACHE_MAXSIZE: int = 128

    def __init__(self, memory: VectorMemory, rrf_k: int = 60):
        self.memory = memory
        self.rrf_k = rrf_k

    def _extract_ngrams(self, text: str, n: int = 3) -> Set[str]:
        cleaned = f" {text.lower().strip()} "
        if len(cleaned) < n:
            return {cleaned}
        if n == 3:
            return set(map(self._STR_JOIN, zip(cleaned, cleaned[1:], cleaned[2:])))
        return {cleaned[i:i+n] for i in range(len(cleaned) - n + 1)}

    def _extract_query_ngrams(self, text: str):
        if len(text) <= 160:
            qc = HybridRRFRetriever._QUERY_NGRAM_CACHE
            cached = qc.get(text)
            if cached is not None:
                qc.move_to_end(text)
                return cached
            cleaned = f" {text.lower().strip()} "
            res = frozenset((cleaned,)) if len(cleaned) < 3 else frozenset(map(self._STR_JOIN, zip(cleaned, cleaned[1:], cleaned[2:])))
            qc[text] = res
            if len(qc) > HybridRRFRetriever._QUERY_NGRAM_CACHE_MAXSIZE:
                qc.popitem(last=False)
            return res
        return self._extract_ngrams(text, n=3)

    def search(self, query: str, top_k: int = 5, min_score: float = 0.001) -> List[Dict[str, Any]]:
        docs = self.memory.documents
        if not docs:
            return []

        hybrid_cache = getattr(self.memory, "_hybrid_cache", None)
        cache_key = None
        if hybrid_cache is not None:
            cache_key = (getattr(self.memory, "_corpus_version", 0), self.rrf_k, query, top_k, min_score)
            cached = hybrid_cache.get(cache_key)
            if cached is not None:
                hybrid_cache.move_to_end(cache_key)
                return [item.copy() for item in cached]

        # 1. BM25 Lexical Ranking (zero-dict fast path) + single-pass RRF init
        if hasattr(self.memory, "_bm25_rank_ids"):
            bm25_ids = self.memory._bm25_rank_ids(query)
        else:
            bm25_ids = [item["id"] for item in self.memory.search(query, top_k=len(docs), min_score=0.0)]
        rrf_k = self.rrf_k
        recip60_1 = self._RRF_RECIP_60_1 if rrf_k == 60 else None
        if recip60_1 is not None and len(bm25_ids) < 512:
            rrf_scores: Dict[str, float] = dict(zip(bm25_ids, recip60_1))
        else:
            rrf_scores = {doc_id: 1.0 / (rrf_k + rank) for rank, doc_id in enumerate(bm25_ids, start=1)}

        # 2. Subword n-gram dense similarity ranking (count-based inverted index accumulation)
        q_ngrams = self._extract_query_ngrams(query)
        len_q = len(q_ngrams)
        ngram_cache = getattr(self.memory, "_ngram_cache", None)
        ngram_index = getattr(self.memory, "_ngram_index", None)
        if ngram_cache is not None and ngram_index is not None:
            ngram_lens = getattr(self.memory, "_ngram_lens", None)
            if ngram_lens is None:
                ngram_lens = {d_id: len(ng) for d_id, ng in ngram_cache.items()}
                self.memory._ngram_lens = ngram_lens
            if getattr(self.memory, "_ngram_index_dirty", True):
                idx_get = ngram_index.get
                for d_id, doc in docs.items():
                    if d_id in ngram_cache:
                        if d_id not in ngram_lens:
                            ngram_lens[d_id] = len(ngram_cache[d_id])
                        continue
                    d_ng = self._extract_ngrams(doc.get("content", ""), n=3)
                    ngram_cache[d_id] = d_ng
                    ngram_lens[d_id] = len(d_ng)
                    for ng in d_ng:
                        b = idx_get(ng)
                        if b is None:
                            ngram_index[ng] = {d_id}
                        else:
                            b.add(d_id)
                self.memory._ngram_index_dirty = False
            idx_get = ngram_index.get
            if _c_count_elements is not None:
                inter_counts: Dict[str, int] = {}
                for ng in q_ngrams:
                    b = idx_get(ng)
                    if b is not None:
                        _c_count_elements(inter_counts, b)
            else:
                inter_counts = Counter()
                ic_update = inter_counts.update
                for ng in q_ngrams:
                    b = idx_get(ng)
                    if b is not None:
                        ic_update(b)
            subword_scores = [
                (inter / (len_q + ngram_lens[doc_id] - inter), doc_id)
                for doc_id, inter in inter_counts.items()
            ]
        else:
            subword_scores = []
            for doc_id, doc in docs.items():
                d_ngrams = self._extract_ngrams(doc.get("content", ""), n=3)
                inter = len(q_ngrams & d_ngrams)
                if inter > 0:
                    subword_scores.append((inter / (len_q + len(d_ngrams) - inter), doc_id))

        subword_scores.sort(reverse=True)
        if recip60_1 is not None and len(subword_scores) < 512:
            for (_, doc_id), recip in zip(subword_scores, recip60_1):
                try:
                    rrf_scores[doc_id] += recip
                except KeyError:
                    rrf_scores[doc_id] = recip
        else:
            for rank, (_, doc_id) in enumerate(subword_scores, start=1):
                recip = 1.0 / (rrf_k + rank)
                try:
                    rrf_scores[doc_id] += recip
                except KeyError:
                    rrf_scores[doc_id] = recip

        # 3. Top-K heap selection (C-level key=__getitem__ fast-path when min_score bound is guaranteed)
        if min_score <= 0.0 or (rrf_k == 60 and min_score <= 0.001 and len(rrf_scores) <= 940):
            top_keys = heapq.nlargest(top_k, rrf_scores, key=rrf_scores.__getitem__)
            top_items = [(rrf_scores[d], d) for d in top_keys]
        else:
            top_items = heapq.nlargest(
                top_k,
                ((score, doc_id) for doc_id, score in rrf_scores.items() if score >= min_score),
            )

        bm25_ranks: Dict[str, int] = {}
        subword_ranks: Dict[str, int] = {}
        if top_items:
            top_ids = {doc_id for _, doc_id in top_items}
            n_top = len(top_ids)
            for rank, doc_id in enumerate(bm25_ids, start=1):
                if doc_id in top_ids:
                    bm25_ranks[doc_id] = rank
                    if len(bm25_ranks) == n_top:
                        break
            for rank, (_, doc_id) in enumerate(subword_scores, start=1):
                if doc_id in top_ids:
                    subword_ranks[doc_id] = rank
                    if len(subword_ranks) == n_top:
                        break

        results = [
            {
                "id": doc_id,
                "content": docs[doc_id].get("content", ""),
                "metadata": docs[doc_id].get("metadata", {}),
                "score": round(r_score, 5),
                "bm25_rank": bm25_ranks.get(doc_id),
                "subword_rank": subword_ranks.get(doc_id),
            }
            for r_score, doc_id in top_items
        ]
        if hybrid_cache is not None and cache_key is not None:
            hybrid_cache[cache_key] = [dict(item) for item in results]
            if len(hybrid_cache) > getattr(self.memory, "_cache_maxsize", 256):
                hybrid_cache.popitem(last=False)
        return results
