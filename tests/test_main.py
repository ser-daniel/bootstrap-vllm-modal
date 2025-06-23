"""Tests for the main module."""

from solo_reader_lm.main import hello_world


def test_hello_world(capsys):
    """Test the hello_world function."""
    hello_world()
    captured = capsys.readouterr()
    assert "Hello, World!" in captured.out


def test_import():
    """Test that the module can be imported."""
    from solo_reader_lm import main

    assert hasattr(main, "hello_world")
