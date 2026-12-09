from work_memory.core.sparse import encode_document, encode_query, tokenize


def test_tokenize_folds_accents_and_drops_stopwords():
    assert tokenize("La Décision sur l'API Atlas") == ["decision", "api", "atlas"]


def test_query_terms_match_document_terms():
    doc_idx, doc_val = encode_document("Revue du modèle de données Atlas avec Marc")
    q_idx, _ = encode_query("atlas marc")
    assert set(q_idx) <= set(doc_idx)
    assert all(v > 0 for v in doc_val)


def test_term_frequency_saturates():
    one_idx, one_val = encode_document("snow")
    many_idx, many_val = encode_document("snow " * 50)
    assert one_idx == many_idx
    assert one_val[0] < many_val[0] < 2.2 + 1e-9  # bounded by k1 + 1


def test_deterministic_and_sorted():
    a = encode_document("Acme orchestrator MCP")
    b = encode_document("Acme orchestrator MCP")
    assert a == b
    assert a[0] == sorted(a[0])


def test_empty():
    assert encode_document("") == ([], [])
    assert encode_query("le la les") == ([], [])
