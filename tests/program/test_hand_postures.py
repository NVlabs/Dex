"""The named hand postures come from the robot's cell: KA records its skill postures on its
hand rig, and a hand that records none has an empty table."""

from __future__ import annotations

import pytest

from dextrah.robots import robot_cell
from dextrah.robots.kuka_allegro import constants


def test_the_ka_hand_records_the_ka_skill_postures():
    hand = robot_cell("kuka_allegro").hands["primary"]
    assert hand.postures == {name: tuple(q) for name, q in constants.HAND_POSTURE_Q.items()}


@pytest.mark.parametrize("profile_name", ["rizon4s_sharpa"])
def test_hands_without_skill_postures_record_none(profile_name):
    assert all(hand.postures == {} for hand in robot_cell(profile_name).hands.values())
