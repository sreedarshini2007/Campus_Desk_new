import pytest

import db


def test_database_and_tables_are_created_automatically(tmp_path):
    database_path = tmp_path / "auto.sqlite"

    db.save_chat_message(
        "session-a",
        "user",
        "Hello",
        database_path,
    )

    with db._connection(database_path) as connection:
        table_names = {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        foreign_key_check = connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()

    assert {"chat_sessions", "chat_messages", "complaints"} <= table_names
    assert foreign_key_check == []


def test_messages_are_stored_with_their_chat_session(tmp_path):
    database_path = tmp_path / "test.sqlite"
    db.initialize_database(database_path)

    db.save_chat_message("session-a", "user", "Hello", database_path)
    db.save_chat_message("session-a", "assistant", "Welcome", database_path)
    db.save_chat_message("session-b", "user", "Separate chat", database_path)

    messages = db.get_chat_messages("session-a", database_path)
    assert [message["role"] for message in messages] == ["user", "assistant"]
    assert [message["content"] for message in messages] == ["Hello", "Welcome"]


def test_blank_messages_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="cannot be blank"):
        db.save_chat_message("session-a", "user", "   ", tmp_path / "test.sqlite")


def test_invalid_message_role_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="role"):
        db.save_chat_message(
            "session-a",
            ["user"],
            "Hello",
            tmp_path / "test.sqlite",
        )


def test_complaint_receives_database_id(tmp_path):
    database_path = tmp_path / "test.sqlite"
    db.initialize_database(database_path)

    complaint = db.create_complaint(
        "Library",
        "A chair is damaged.",
        database_path,
    )

    assert complaint["id"] == 1
    assert complaint["status"] == "Open"


def test_session_key_is_treated_as_data_not_sql(tmp_path):
    database_path = tmp_path / "test.sqlite"
    session_key = "session-a' OR 1=1 --"
    db.save_chat_message(
        session_key,
        "user",
        "Hello",
        database_path,
    )

    messages = db.get_chat_messages(session_key, database_path)

    assert len(messages) == 1
    assert messages[0]["content"] == "Hello"


def test_complaint_ids_are_unique(tmp_path):
    database_path = tmp_path / "test.sqlite"

    first = db.create_complaint(
        "Library",
        "A chair is damaged.",
        database_path,
    )
    second = db.create_complaint(
        "Hostel",
        "A light is not working.",
        database_path,
    )

    assert first["id"] != second["id"]
