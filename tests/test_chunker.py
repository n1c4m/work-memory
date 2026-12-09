from work_memory.ingestion.chunker import ENCODING, chunk_text, chunk_transcript, extract_speakers


def test_speakers_detected_per_turn_line():
    transcript = "\n".join(
        [
            "Me: [00:00] Bonjour à tous.",
            "Them: [00:05] Salut, on commence ?",
            "Noémie Martin: [00:09] Oui, allons-y.",
            "Speaker A: [00:12] Ok.",
        ]
    )
    chunks = chunk_transcript(transcript)
    assert len(chunks) == 1
    assert chunks[0].speakers == ["Me", "Noémie Martin", "Speaker A", "Them"]
    assert chunks[0].text.count("\n") == 3  # line structure preserved


def test_no_chunk_exceeds_budget_and_overlap_is_carried():
    lines = [f"Me: [00:{i:02d}] " + f"phrase numéro {i} avec du contenu. " * 6 for i in range(60)]
    chunks = chunk_transcript("\n".join(lines), chunk_size=200, chunk_overlap=60)
    assert len(chunks) > 3
    assert all(len(ENCODING.encode(c.text)) <= 200 + 5 for c in chunks)
    # The last line of chunk N reappears at the start of chunk N+1.
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert a.text.splitlines()[-1] in b.text


def test_giant_line_without_punctuation_is_split_by_tokens():
    table_row = " | ".join(f"cell{i}" for i in range(5000))
    chunks = chunk_text(table_row, chunk_size=300)
    assert len(chunks) > 5
    assert all(c.token_count <= 300 for c in chunks)


def test_long_turn_is_split_on_sentences():
    turn = "Me: [00:00] " + " ".join(f"Phrase {i} est importante." for i in range(400))
    chunks = chunk_transcript(turn, chunk_size=150)
    assert len(chunks) > 3
    assert all(c.token_count <= 150 for c in chunks)
    assert chunks[0].text.startswith("Me: [00:00] Phrase 0 est importante.")
    # Every chunk cut from the turn still says who is speaking.
    assert chunks[1].text.startswith("Me: Phrase")
    assert all(c.speakers == ["Me"] for c in chunks)


def test_split_turn_keeps_a_bracketed_speaker_label():
    turn = "[John Smith] " + " ".join(f"Sentence number {i} matters." for i in range(300))
    chunks = chunk_transcript(turn, chunk_size=120)
    assert len(chunks) > 3
    assert all(c.speakers == ["John Smith"] for c in chunks)
    assert all(line.startswith("[John Smith] ") for c in chunks for line in c.text.splitlines())


def test_split_document_line_is_not_given_a_speaker_label():
    line = "Note: " + " ".join(f"Point {i} is listed." for i in range(300))
    chunks = chunk_text(line, chunk_size=120)
    assert len(chunks) > 3
    assert not chunks[1].text.startswith("Note:")


def test_documents_do_not_report_speakers():
    chunks = chunk_text("Note: something important\nArchitecture: event driven")
    assert chunks[0].speakers == []


def test_empty_input():
    assert chunk_text("") == []
    assert chunk_text("   \n  ") == []


def test_extract_speakers_ignores_plain_lines():
    assert extract_speakers("just text\n12: not a speaker") == []
