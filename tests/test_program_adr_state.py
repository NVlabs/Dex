"""Program ADR checkpoint hooks exercise the real node and tensor engine."""

import io

import pytest
import torch

from tests.program.adr_env_fake import CPUProgramEnv


class TestAdrStateHooks:
    def test_get_initializes_real_stepper_before_first_reset(self) -> None:
        env = CPUProgramEnv(level=37)
        assert env.get_adr_state() == {"adr_increment": 37}
        assert env.stepper.num_increments() == 37

    @pytest.mark.parametrize("reset_first", [False, True])
    def test_restore_updates_real_adr_and_owned_buffer(self, reset_first: bool) -> None:
        env = CPUProgramEnv()
        if reset_first:
            env.program.reset()
        buf = env.program.buffer("adr_stepper.adr_level")
        env.set_adr_state({"adr_increment": 42})
        assert env.stepper.num_increments() == 42
        assert int(env.stepper.local_increment) == 42
        assert env.program.buffer("adr_stepper.adr_level") is buf
        assert float(buf) == 42.0
        assert env.event_manager.term.params["friction"] == pytest.approx((0.16, 2.68))
        assert env.event_manager.reset_count == 0

    def test_node_public_setter_publishes_without_advancing(self) -> None:
        env = CPUProgramEnv(min_steps=0)
        env.success.set(torch.tensor(1.0))
        env.stepper.set_num_increments(42)
        assert env.stepper.num_increments() == 42
        assert float(env.program.buffer("adr_stepper.adr_level")) == 42.0
        assert env.event_manager.reset_count == 0

    def test_restore_restarts_advancement_cooldown(self) -> None:
        env = CPUProgramEnv()
        env.success.set(torch.tensor(1.0))
        env.program.reset()
        env.program.reset()
        env.set_adr_state({"adr_increment": 13})
        env.program.reset()
        env.program.reset()
        assert env.stepper.num_increments() == 13
        env.program.reset()
        assert env.stepper.num_increments() == 14
        assert float(env.program.buffer("adr_stepper.adr_level")) == 14.0
        assert env.event_manager.reset_count == 1

    def test_checkpoint_saves_cross_rank_minimum_and_restores_sync_gate(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        env = CPUProgramEnv(level=37, min_steps=0)
        env.program.reset()
        env.success.set(torch.tensor(1.0))
        monkeypatch.setenv("WORLD_SIZE", "2")

        def reduce_min(value: torch.Tensor, *, op: torch.distributed.ReduceOp) -> None:
            assert op == torch.distributed.ReduceOp.MIN
            value.fill_(35)

        monkeypatch.setattr(torch.distributed, "all_reduce", reduce_min)
        env.program.sync_multi_gpu()
        # The checkpoint carries the cross-rank minimum; the local
        # ranges and the published level stay where this rank is.
        state = env.get_adr_state()
        assert state == {"adr_increment": 35}
        assert env.stepper.num_increments() == 37
        assert float(env.program.buffer("adr_stepper.adr_level")) == 37.0
        env.program.reset()
        assert env.stepper.num_increments() == 37
        assert env.event_manager.reset_count == 0

        # Restoring it realigns every rank at the minimum, with the
        # synchronization gate open again.
        env.set_adr_state(state)
        assert env.stepper.num_increments() == 35
        assert float(env.program.buffer("adr_stepper.adr_level")) == 35.0
        env.program.reset()
        assert env.stepper.num_increments() == 36
        assert float(env.program.buffer("adr_stepper.adr_level")) == 36.0
        assert env.event_manager.reset_count == 1

    def test_round_trip_through_a_checkpoint(self) -> None:
        src = CPUProgramEnv(level=13)
        src.program.reset()
        checkpoint = io.BytesIO()
        torch.save({"env_state": src.get_adr_state()}, checkpoint)
        checkpoint.seek(0)
        dst = CPUProgramEnv()
        state = torch.load(checkpoint, weights_only=True)["env_state"]
        dst.set_adr_state(state)
        assert dst.get_adr_state() == {"adr_increment": 13}
        assert float(dst.program.buffer("adr_stepper.adr_level")) == 13.0

    def test_missing_env_state_refuses_unless_opted_in(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env = CPUProgramEnv(level=7)
        env.program.reset()
        with pytest.raises(ValueError, match="--allow_missing_adr_state"):
            env.set_adr_state(None)
        assert env.get_adr_state() == {"adr_increment": 7}

        env.set_adr_state(None, allow_missing=True)
        assert env.get_adr_state() == {"adr_increment": 7}
        assert "no ADR env_state" in capsys.readouterr().out

    def test_no_stepper_node_accepts_only_zero_or_none(self) -> None:
        env = CPUProgramEnv(with_stepper=False)
        assert env.get_adr_state() == {"adr_increment": 0}
        env.set_adr_state(None)
        env.set_adr_state({"adr_increment": 0})
        with pytest.raises(ValueError, match="no ADR stepper"):
            env.set_adr_state({"adr_increment": 9})

    def test_invalid_adr_configuration_fails_on_checkpoint_read(self) -> None:
        env = CPUProgramEnv()
        del env.cfg.adr_cfg_dict["num_increments"]
        with pytest.raises(KeyError, match="num_increments"):
            env.get_adr_state()


class TestCurriculumTrackStateHooks:
    def test_get_includes_track_blobs(self) -> None:
        env = CPUProgramEnv(level=5, track_level=7)
        state = env.get_adr_state()
        assert state["adr_increment"] == 5
        assert state["tracks"] == {"difficulty_track": env.track.blob}

    def test_set_restores_track_blobs(self) -> None:
        env = CPUProgramEnv(track_level=3)
        env.set_adr_state({"adr_increment": 2, "tracks": {"difficulty_track": {"level": 9}}})
        assert env.track.applied == {"level": 9}
        assert env.stepper.num_increments() == 2

    def test_live_track_missing_from_blob_warns(self, capsys: pytest.CaptureFixture[str]) -> None:
        env = CPUProgramEnv(track_level=3)
        env.set_adr_state({"adr_increment": 2})
        assert env.track.applied is None
        assert "no blob for curriculum track" in capsys.readouterr().out

    def test_unmatched_track_blob_warns(self, capsys: pytest.CaptureFixture[str]) -> None:
        env = CPUProgramEnv()
        env.set_adr_state({"adr_increment": 2, "tracks": {"ghost_track": {"level": 4}}})
        assert "no matching node" in capsys.readouterr().out

    def test_a_track_is_selected_by_its_marker_not_its_name(self) -> None:
        env = CPUProgramEnv(track_level=7, track_name="goal_ladder")
        assert env.get_adr_state()["tracks"] == {"goal_ladder": env.track.blob}
        env.set_adr_state({"adr_increment": 2, "tracks": {"goal_ladder": {"level": 9}}})
        assert env.track.applied == {"level": 9}

    def test_an_unmarked_node_named_like_a_track_is_not_carried(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        env = CPUProgramEnv(track_level=3, unmarked_name="decoy_track")
        assert set(env.get_adr_state()["tracks"]) == {"difficulty_track"}
        env.set_adr_state(
            {
                "adr_increment": 2,
                "tracks": {"difficulty_track": {"level": 4}, "decoy_track": {"level": 4}},
            }
        )
        assert "'decoy_track' has no matching node" in capsys.readouterr().out

    def test_track_restore_survives_missing_stepper(self) -> None:
        # Without a stepper only increment 0 is a valid state (the port's rule).
        env = CPUProgramEnv(with_stepper=False, track_level=3)
        env.set_adr_state({"adr_increment": 0, "tracks": {"difficulty_track": {"level": 9}}})
        assert env.track.applied == {"level": 9}
