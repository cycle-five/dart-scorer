"""The label page: its text, and its page script (run in node)."""

import json
import re
import shutil
import subprocess

import pytest

from dartscorer.labelkit import KIT_CSS, KIT_JS, KIT_SCRIPT
from dartscorer.labelpage import LABEL_PAGE, LABEL_PAGE_JS, LABEL_SCRIPT

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node not installed")


def test_page_is_self_contained():
    assert LABEL_SCRIPT in LABEL_PAGE
    assert "<title>Label</title>" in LABEL_PAGE
    stripped = LABEL_PAGE.replace("http://www.w3.org/2000/svg", "")
    assert "http://" not in stripped and "https://" not in stripped and "@import" not in stripped
    assert "setInterval" not in LABEL_PAGE


def test_page_names_the_click_convention():
    assert "where the steel point enters the board" in LABEL_PAGE


def test_page_holds_the_kit_once_and_nothing_of_the_old_editor():
    assert LABEL_PAGE.count(KIT_SCRIPT) == 1 and LABEL_PAGE.count(KIT_CSS) == 1
    for gone in ("startTips", "needsSave", "rowNotes", "nearestTip", "flagWords", "/api/label/frames",
                 "/api/label/rounds/", 'id="marks"', 'id="lens"'):
        assert gone not in LABEL_PAGE, gone
    assert "LabelKit.mount" in LABEL_PAGE


def test_page_offers_the_unlabelled_filter_and_a_to_do_button():
    assert '["unlabelled", "Unlabelled"]' in LABEL_PAGE
    assert '"To do"' in LABEL_PAGE and "to do only" not in LABEL_PAGE


def test_page_takes_no_key_of_its_own():
    # the kit owns every key; the page adds no listener, and nothing for a letter key
    assert "keydown" not in LABEL_PAGE_JS and "keyup" not in LABEL_PAGE_JS and "keypress" not in LABEL_PAGE_JS


def test_page_hands_round_changes_to_the_queue_and_leaves_close_out():
    mount = LABEL_PAGE_JS[LABEL_PAGE_JS.index("LabelKit.mount"):]
    mount = mount[:mount.index("});")]
    assert "onNextRound" in mount and "onPrevRound" in mount and "onSaved" in mount
    assert "onClose" not in mount


def test_page_does_not_use_the_legacy_queue_keys():
    for legacy in (".frames", ".done", "counts.excluded", "counts.frames"):
        assert legacy not in LABEL_PAGE_JS, legacy


@needs_node
def test_script_parses(tmp_path):
    f = tmp_path / "label.js"
    f.write_text(LABEL_SCRIPT)
    assert subprocess.run([NODE, "--check", str(f)], capture_output=True).returncode == 0


@needs_node
def test_page_script_names_do_not_collide_with_the_kit(tmp_path):
    # a top-level name declared twice would stop the whole page
    def names(src):
        return set(re.findall(r"^(?:function|const|let|var)\s+(\w+)", src, re.M))

    assert names(LABEL_PAGE_JS) & names(KIT_SCRIPT) == set()


@needs_node
def test_every_kit_key_has_a_button_on_the_page():
    # the page's keys are the kit's: each action has a button the kit draws
    out = subprocess.run([NODE, "-e", KIT_JS + "\nconsole.log(JSON.stringify(Object.values(KEY_ACTIONS)))"],
                         capture_output=True, text=True, timeout=30)
    actions = set(json.loads(out.stdout))
    assert actions
    for action in actions:
        assert f'act: "{action}"' in KIT_SCRIPT, action


def test_open_in_history_and_navigation_guards():
    assert '"Open in History"' in LABEL_PAGE_JS and "navigate(openInHistory)" in LABEL_PAGE_JS
    assert '"/?session=" + r.session_id + "&round=" + r.number' in LABEL_PAGE_JS
    assert "if (S.loading) return;" in LABEL_PAGE_JS            # nothing while a queue load is in flight
    assert "navigate(S.offline)" in LABEL_PAGE_JS               # retry asks about unsaved points too
    assert "canNextRound" in LABEL_PAGE_JS and "canPrevRound" in LABEL_PAGE_JS
