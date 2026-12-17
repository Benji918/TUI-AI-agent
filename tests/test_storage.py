from tui_ai_agent.storage import ConversationStore


def test_conversation_store_persists_threads_and_titles(tmp_path) -> None:
    database = tmp_path / "conversations.sqlite3"
    store = ConversationStore(database)
    first_thread = store.create()
    store.update_title_if_new(first_thread, "Plan a team lunch")
    store.close()

    reopened = ConversationStore(database)
    conversations = reopened.list_conversations()
    assert conversations[0].thread_id == first_thread
    assert conversations[0].title == "Plan a team lunch"
    assert reopened.ensure_conversation() == first_thread
    reopened.close()
