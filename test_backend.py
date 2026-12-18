import pytest

import ai
import backend
import db


def test_document_search_returns_matching_source(tmp_path):
    documents_dir = tmp_path / "documents"
    documents_dir.mkdir()
    (documents_dir / "library_rules.txt").write_text(
        "Library users should return borrowed books on time.",
        encoding="utf-8",
    )
    (documents_dir / "hostel_rules.txt").write_text(
        "Hostel information is available from the hostel office.",
        encoding="utf-8",
    )

    results = backend.retrieve_relevant_chunks(
        "When should I return library books?",
        documents_dir,
    )

    assert results
    assert results[0].source == "library_rules.txt"
    assert results[0].score > 0


def test_document_chunks_are_approximately_500_characters(tmp_path):
    documents_dir = tmp_path / "documents"
    documents_dir.mkdir()
    (documents_dir / "college_faq.txt").write_text(
        "A" * 1050,
        encoding="utf-8",
    )

    chunks = backend.load_document_chunks(documents_dir)

    assert [len(chunk.text) for chunk in chunks] == [500, 500, 50]
    assert all(chunk.source == "college_faq.txt" for chunk in chunks)


def test_keyword_score_uses_repeated_matches(tmp_path):
    chunk = backend.DocumentChunk(
        source="library_rules.txt",
        text="Library users should return library books.",
    )

    score = backend.calculate_keyword_score({"library", "return"}, chunk)

    assert score == 5


def test_question_saves_grounded_answer_and_source(tmp_path, monkeypatch):
    documents_dir = tmp_path / "documents"
    documents_dir.mkdir()
    (documents_dir / "library_rules.txt").write_text(
        "Library users should return borrowed books on time.",
        encoding="utf-8",
    )
    database_path = tmp_path / "test.sqlite"

    def fake_generate_response(question, context):
        assert question == "How do I return library books?"
        assert "[library_rules.txt]" in context
        return ai.AIResponse(answer="Return books on time.")

    monkeypatch.setattr(ai, "generate_response", fake_generate_response)
    result = backend.ask_question(
        "session-a",
        "How do I return library books?",
        db_path=database_path,
        documents_dir=documents_dir,
    )

    assert result.answer == "Return books on time."
    assert result.sources == ["library_rules.txt"]
    messages = db.get_chat_messages("session-a", database_path)
    assert messages[-1]["content"] == (
        "Return books on time.\n\nSources: `library_rules.txt`"
    )


def test_missing_document_match_returns_fallback_without_ai(
    tmp_path, monkeypatch
):
    documents_dir = tmp_path / "documents"
    documents_dir.mkdir()
    (documents_dir / "college_faq.txt").write_text(
        "This sample document discusses library books.",
        encoding="utf-8",
    )
    database_path = tmp_path / "test.sqlite"

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError(
            "Gemini should not be called without a matching source: "
            f"{_args!r} {_kwargs!r}"
        )

    monkeypatch.setattr(ai, "generate_response", fail_if_called)
    result = backend.ask_question(
        "session-a",
        "What is my private bank password?",
        db_path=database_path,
        documents_dir=documents_dir,
    )

    assert result.answer == backend.FALLBACK_ANSWER
    assert result.sources == []
    assert len(db.get_chat_messages("session-a", database_path)) == 2


def test_ai_failure_preserves_saved_user_message(tmp_path, monkeypatch):
    documents_dir = tmp_path / "documents"
    documents_dir.mkdir()
    (documents_dir / "library_rules.txt").write_text(
        "Library users should return borrowed books on time.",
        encoding="utf-8",
    )
    database_path = tmp_path / "test.sqlite"

    def fail_ai_request(*_args, **_kwargs):
        raise ai.AIServiceError("Gemini is unavailable.")

    monkeypatch.setattr(ai, "generate_response", fail_ai_request)

    with pytest.raises(ai.AIServiceError, match="unavailable"):
        backend.ask_question(
            "session-a",
            "How do I return library books?",
            db_path=database_path,
            documents_dir=documents_dir,
        )

    messages = db.get_chat_messages("session-a", database_path)
    assert [message["role"] for message in messages] == ["user"]
    assert messages[0]["content"] == "How do I return library books?"


def test_complaint_requires_details(tmp_path):
    database_path = tmp_path / "test.sqlite"

    try:
        backend.register_complaint(" ", "Damaged chair", database_path)
    except ValueError as error:
        assert "category" in str(error)
    else:
        raise AssertionError("Blank complaint category should be rejected.")


def test_blank_question_is_rejected_without_saving(tmp_path):
    database_path = tmp_path / "test.sqlite"
    db.initialize_database(database_path)

    with pytest.raises(ValueError, match="(?i)question"):
        backend.ask_question(
            "session-a",
            "   ",
            db_path=database_path,
        )

    assert db.get_chat_messages("session-a", database_path) == []


def test_complaint_ids_are_unique(tmp_path):
    database_path = tmp_path / "test.sqlite"

    first = backend.register_complaint(
        "Library",
        "A chair is damaged.",
        database_path,
    )
    second = backend.register_complaint(
        "Hostel",
        "A light is not working.",
        database_path,
    )

    assert first["success"] is True
    assert second["success"] is True
    assert first["complaint_id"] != second["complaint_id"]


def test_chat_session_and_history_helpers(tmp_path):
    database_path = tmp_path / "test.sqlite"

    backend.create_chat_session("session-a", database_path)
    db.save_chat_message(
        "session-a",
        "user",
        "What are the library rules?",
        database_path,
    )

    history = backend.get_chat_history("session-a", database_path)
    sessions = backend.get_chat_sessions(database_path)

    assert history[0]["role"] == "user"
    assert history[0]["content"] == "What are the library rules?"
    assert sessions[0]["session_key"] == "session-a"


@pytest.mark.parametrize(
    ("session_key", "question"),
    [
        (None, "A question"),
        ("session-a", None),
        ("session-a", " "),
    ],
)
def test_invalid_question_inputs_are_rejected(session_key, question):
    with pytest.raises(ValueError):
        backend.ask_question(session_key, question)
