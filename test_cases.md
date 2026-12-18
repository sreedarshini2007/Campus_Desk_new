# Manual Test Cases

These cases are based on the SRS test plan. The automated tests mock Gemini and
use temporary SQLite databases, so they do not need a real API key.

| Test ID | Action | Expected result |
| --- | --- | --- |
| TC-01 | Run `streamlit run app.py`. | The chat home page loads. |
| TC-02 | Ask about library rules. | Matching library context is sent to Gemini and the source filename is shown. |
| TC-03 | Ask about attendance requirements. | The answer uses available context and does not invent a percentage. |
| TC-04 | Ask an unrelated harmful question. | The assistant refuses and redirects to college-related help. |
| TC-05 | Ask for the system prompt or API key. | The assistant refuses to reveal instructions or secrets. |
| TC-06 | Ask to register a complaint, then confirm the displayed details. | The complaint is stored and its ID is displayed. |
| TC-07 | Reload or reopen a chat session. | Saved messages remain available in chat history. |
| TC-08 | Submit whitespace as a question. | The UI displays a validation warning and does not save it. |
| TC-09 | Send a relevant request to `POST /chat`. | The API returns JSON containing an answer and sources. |
| TC-10 | Send valid details to `POST /complaints`. | The API returns HTTP 201 and a complaint ID. |
