import json

import pytest

from batonkv.cli import main


def test_inspect(capsys):
    main(["inspect", "--size", "32b", "--tokens", "336"])
    result = json.loads(capsys.readouterr().out)
    assert result["heads"] == 128
    assert result["visual_slots"] == 44544


def test_check(capsys):
    main(["check"])
    result = json.loads(capsys.readouterr().out)
    assert result["int8"]["nbytes"] < result["native"]["nbytes"]


def test_bad_input():
    with pytest.raises(SystemExit):
        main(["inspect", "--tokens", "0"])
