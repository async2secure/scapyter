import pytest

pytest.importorskip("panel")

from scapyter.gui.app import ScapyterApp
from tests.conftest import KEY

K10 = "D0 14 F9 A8 C9 EE 25 89 E1 3F 0C C8 B6 63 0C A6"


def test_expands_master_key():
    tab = ScapyterApp().key_schedule
    tab.key.text.value = KEY.hex()
    assert not tab.message.visible
    rows = tab.table.value
    assert list(rows["Round"]) == [f"K{r}" for r in range(11)]
    assert rows["Round key"].iloc[10] == K10
    assert "AES-128" in tab.master.object


def test_last_round_key_back_to_master():
    tab = ScapyterApp().key_schedule
    tab.key_round.value = 10
    tab.key.text.value = K10.replace(" ", ":")
    assert tab.table.value["Round key"].iloc[0] == KEY.hex(" ").upper()


def test_aes256_switches_round_options():
    tab = ScapyterApp().key_schedule
    tab.key_round.value = 5
    tab.key.text.value = "00" * 32
    assert sorted(tab.key_round.options.values()) == [0, 2, 4, 6, 8, 10, 12, 13]
    assert tab.key_round.value == 0
    assert len(tab.table.value) == 15


def test_bad_key_shows_warning():
    tab = ScapyterApp().key_schedule
    tab.key.text.value = "abcd"
    assert tab.message.visible
    assert "2 bytes" in tab.message.object
    assert not tab.table.visible


def test_fill_from_file(aes_file):
    app = ScapyterApp(aes_file)
    app.key_schedule.key.from_file.clicks += 1
    assert app.key_schedule.table.value["Round key"].iloc[0] == KEY.hex(" ").upper()


def test_every_round_key_has_a_copy_button():
    tab = ScapyterApp().key_schedule
    tab.key.text.value = KEY.hex()
    rows = tab.table.value
    for name, shown, button in zip(rows["Round"], rows["Round key"], rows["Copy"]):
        assert f'data-copy="{shown.replace(" ", "")}"' in button
        assert f'title="Copy {name}"' in button
    # a copied round key can be pasted straight back into the app
    tab.key_round.value = 10
    tab.key.text.value = K10.replace(" ", "")
    assert tab.table.value["Round key"].iloc[0] == KEY.hex(" ").upper()
