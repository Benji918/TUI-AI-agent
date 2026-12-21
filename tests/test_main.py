import logging

from tui_ai_agent.__main__ import _configure_logging


def test_python_logging_and_warnings_are_configured_for_file_output(
    monkeypatch,
    tmp_path,
) -> None:
    captured = {}
    warnings = []
    monkeypatch.setattr("tui_ai_agent.__main__.Path.home", lambda: tmp_path)
    monkeypatch.setattr(logging, "basicConfig", lambda **options: captured.update(options))
    monkeypatch.setattr(logging, "captureWarnings", warnings.append)

    log_dir = _configure_logging()

    try:
        assert log_dir == tmp_path / ".daymark" / "logs"
        assert log_dir.is_dir()
        assert captured["force"] is True
        assert len(captured["handlers"]) == 1
        assert isinstance(captured["handlers"][0], logging.FileHandler)
        assert captured["handlers"][0].baseFilename == str(log_dir / "daymark.log")
        assert warnings == [True]
    finally:
        for handler in captured.get("handlers", []):
            handler.close()
