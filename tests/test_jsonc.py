import json

import pytest

from model_observatory.jsonc import loads


def test_plain_json_still_works():
    assert loads('{"a": 1, "b": [1, 2]}') == {"a": 1, "b": [1, 2]}


def test_line_comments():
    text = """
    {
      // a comment
      "a": 1, // another one
      "b": 2
    }
    """
    assert loads(text) == {"a": 1, "b": 2}


def test_block_comments_and_trailing_commas():
    text = """
    {
      /* a
         multi-line comment */
      "a": [1, 2, 3,],
      "b": {"x": 1,},
    }
    """
    assert loads(text) == {"a": [1, 2, 3], "b": {"x": 1}}


def test_comment_markers_inside_strings_are_preserved():
    text = r'{"url": "http://example.com", "tricky": "a,] // not a comment"}'
    assert loads(text) == {"url": "http://example.com", "tricky": "a,] // not a comment"}


def test_trailing_comma_after_string_containing_comma_and_bracket():
    text = r'{"a": "x,]",}'
    assert loads(text) == {"a": "x,]"}


def test_escaped_quotes_do_not_confuse_the_parser():
    text = r'{"a": "she said \"hi\", 2", "b": 1,}'
    assert loads(text) == {"a": 'she said "hi", 2', "b": 1}


def test_invalid_json_raises():
    with pytest.raises(json.JSONDecodeError):
        loads("{not json")
