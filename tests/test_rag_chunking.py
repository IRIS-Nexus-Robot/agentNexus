"""Découpage des documents en chunks (agent/rag.py).

C'est ce découpage qui a corrigé l'hallucination des majeures : un petit
document curaté doit tenir d'un seul tenant, sinon sa liste est coupée puis
récupérée à moitié et le modèle la complète de mémoire.
"""
from agent.rag import _chunk_text, CHUNK_SIZE, CHUNK_OVERLAP


def test_texte_vide_donne_aucun_chunk():
    assert _chunk_text("") == []
    assert _chunk_text("   \n\t  ") == []


def test_petit_document_tient_en_un_seul_chunk():
    # Le catalogue des majeures fait ~2900 caractères : il ne doit jamais être
    # scindé, sinon la liste des 10 majeures est tronquée.
    texte = "Catalogue des majeures. " + "x" * 2800
    chunks = _chunk_text(texte)
    assert len(chunks) == 1
    assert chunks[0].startswith("Catalogue des majeures.")


def test_espaces_multiples_normalises():
    # Les PDF produisent beaucoup de blancs : on ne veut pas gaspiller la fenêtre.
    chunks = _chunk_text("mot1   mot2\n\n\tmot3")
    assert chunks == ["mot1 mot2 mot3"]


def test_long_texte_decoupe_en_plusieurs_chunks():
    texte = "a" * 8000
    chunks = _chunk_text(texte)
    # step = 3000 - 300 = 2700 → fenêtres [0:3000], [2700:5700], [5400:8000].
    assert len(chunks) == 3


def test_aucun_chunk_ne_depasse_la_taille_max():
    chunks = _chunk_text("b" * 20000)
    assert all(len(c) <= CHUNK_SIZE for c in chunks)


def test_chevauchement_entre_chunks_consecutifs():
    # La fin d'un chunk doit réapparaître au début du suivant (continuité du
    # contexte). On utilise un texte à caractères distincts pour le vérifier.
    texte = "".join(chr(33 + (i % 90)) for i in range(8000))
    chunks = _chunk_text(texte)
    assert len(chunks) >= 2
    fin_premier = chunks[0][-CHUNK_OVERLAP:]
    debut_second = chunks[1][:CHUNK_OVERLAP]
    assert fin_premier == debut_second


def test_pas_de_chunk_croupion_redondant():
    # Bug historique : l'overlap démarrait un dernier chunk entièrement contenu
    # dans le précédent. Un texte d'exactement CHUNK_SIZE doit donner 1 chunk.
    chunks = _chunk_text("c" * CHUNK_SIZE)
    assert len(chunks) == 1
