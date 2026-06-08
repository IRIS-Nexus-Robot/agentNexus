"""Mémoire de session et résumé glissant (agent/session.py).

Redis et le LLM sont remplacés par des doublures : un faux Redis en mémoire qui
reproduit la sémantique de lrange/ltrim, et un `chat` scriptable. Le repli du
résumé (`_fold_overflow`) est testé directement, de façon synchrone, plutôt que
via le thread d'arrière-plan (déterminisme).
"""
import json
import pytest
import redis

from agent import session
from conftest import FakeMessage


class FakeRedis:
    """Sous-ensemble de Redis suffisant pour session.py, en mémoire."""

    def __init__(self):
        self.store: dict = {}

    def rpush(self, key, *values):
        self.store.setdefault(key, []).extend(values)

    def _slice(self, key, start, end):
        lst = self.store.get(key, [])
        n = len(lst)
        if n == 0:
            return []
        s = start + n if start < 0 else start
        e = end + n if end < 0 else end
        s = max(s, 0)
        e = min(e, n - 1)
        if s > e:
            return []
        return lst[s:e + 1]

    def lrange(self, key, start, end):
        return list(self._slice(key, start, end))

    def ltrim(self, key, start, end):
        self.store[key] = self._slice(key, start, end)

    def expire(self, key, ttl):
        return 1 if key in self.store else 0

    def get(self, key):
        return self.store.get(key)

    def set(self, key, value):
        self.store[key] = value

    def ping(self):
        return True


@pytest.fixture
def fake_redis(monkeypatch):
    fr = FakeRedis()
    monkeypatch.setattr(session, "_redis", fr)
    return fr


def _dump(role, content):
    return json.dumps({"role": role, "content": content}, ensure_ascii=False)


# ── record : déclenchement du repli ─────────────────────────────────────────

def test_record_sous_la_fenetre_ne_replie_pas(fake_redis, monkeypatch):
    appels = []
    monkeypatch.setattr(session, "_spawn_fold", lambda sid, ov: appels.append(ov))
    session.record("s1", "bonjour", "salut")  # 2 messages, sous la fenêtre
    assert appels == []


def test_record_au_dela_de_la_fenetre_replie_le_surplus(fake_redis, monkeypatch):
    # Pré-remplit la fenêtre (10 messages = MAX_TURNS tours).
    key = session._key("s1")
    fake_redis.store[key] = [_dump("user", f"q{i}") for i in range(session._MAX_MESSAGES)]
    appels = []
    monkeypatch.setattr(session, "_spawn_fold", lambda sid, ov: appels.append((sid, ov)))

    session.record("s1", "nouvelle question", "nouvelle réponse")

    assert len(appels) == 1
    sid, overflow = appels[0]
    assert sid == "s1"
    # Les 2 plus anciens messages sortent de la fenêtre → à replier.
    assert overflow == [_dump("user", "q0"), _dump("user", "q1")]


# ── _fold_overflow : intégration au résumé ──────────────────────────────────

def test_fold_integre_le_surplus_dans_le_resume(fake_redis, monkeypatch):
    key = session._key("s1")
    fake_redis.store[key] = [_dump("user", f"q{i}") for i in range(session._MAX_MESSAGES + 2)]
    monkeypatch.setattr(session, "chat", lambda messages, tools=None: FakeMessage(content="RÉSUMÉ"))

    overflow = [_dump("user", "ancien1"), _dump("assistant", "ancien2")]
    session._fold_overflow("s1", overflow)

    # Résumé écrit, et fenêtre resserrée aux MAX_TURNS derniers tours.
    assert fake_redis.store[session._summary_key("s1")] == "RÉSUMÉ"
    assert len(fake_redis.store[key]) == session._MAX_MESSAGES


def test_fold_degrade_si_llm_indisponible(fake_redis, monkeypatch):
    key = session._key("s1")
    fake_redis.store[key] = [_dump("user", f"q{i}") for i in range(session._MAX_MESSAGES + 2)]

    def _boom(messages, tools=None):
        raise session.LLMUnavailable("Ollama KO")

    monkeypatch.setattr(session, "chat", _boom)

    session._fold_overflow("s1", [_dump("user", "ancien")])

    # Pas de résumé écrit, mais la fenêtre est tout de même resserrée
    # (évite une croissance illimitée même quand le LLM est down).
    assert session._summary_key("s1") not in fake_redis.store
    assert len(fake_redis.store[key]) == session._MAX_MESSAGES


# ── get_history : composition résumé + tours récents ─────────────────────────

def test_get_history_prepend_le_resume(fake_redis):
    fake_redis.store[session._summary_key("s1")] = "Marc cherche la salle P103."
    fake_redis.store[session._key("s1")] = [_dump("user", "et le prof ?"), _dump("assistant", "C'est M. Durand.")]

    history = session.get_history("s1")

    assert history[0]["role"] == "system"
    assert "Marc cherche la salle P103." in history[0]["content"]
    assert history[1] == {"role": "user", "content": "et le prof ?"}
    assert history[2] == {"role": "assistant", "content": "C'est M. Durand."}


def test_get_history_sans_resume(fake_redis):
    fake_redis.store[session._key("s1")] = [_dump("user", "salut")]
    history = session.get_history("s1")
    assert history == [{"role": "user", "content": "salut"}]


def test_get_history_redis_ko_renvoie_vide(monkeypatch):
    class BrokenRedis:
        def get(self, *a):
            raise redis.RedisError("down")

        def lrange(self, *a):
            raise redis.RedisError("down")

    monkeypatch.setattr(session, "_redis", BrokenRedis())
    assert session.get_history("s1") == []
