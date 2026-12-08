import pytest
from pydantic import ValidationError

from swarm_rescue.sim.drone import Drone, Status
from swarm_rescue.sim.safety import FlightCommand, SafetyGate


@pytest.fixture
def gate():
    return SafetyGate.for_square(1000, min_separation_m=30, battery_reserve=0.2)


def drone(i, x, y, status=Status.FLYING, battery=1.0):
    return Drone(i, x, y, home=(0, 0), status=status, battery=battery)


def test_unknown_action_is_impossible():
    with pytest.raises(ValidationError):
        FlightCommand(action="fire_missile", drone_id=0)


def test_geofence(gate):
    ds = {0: drone(0, 100, 100)}
    assert gate.check(FlightCommand(action="goto", drone_id=0, waypoints=[(500, 500)]), ds).approved
    v = gate.check(FlightCommand(action="goto", drone_id=0, waypoints=[(1500, 500)]), ds)
    assert not v.approved and "geofence" in v.reason


def test_separation(gate):
    ds = {0: drone(0, 100, 100), 1: drone(1, 400, 400)}
    v = gate.check(FlightCommand(action="goto", drone_id=0, waypoints=[(410, 400)]), ds)
    assert not v.approved and "drone 1" in v.reason


def test_battery_reserve(gate):
    ds = {0: drone(0, 900, 900, battery=0.25)}
    v = gate.check(FlightCommand(action="goto", drone_id=0, waypoints=[(950, 950)]), ds)
    assert not v.approved and "battery" in v.reason


def test_return_home_always_allowed(gate):
    ds = {0: drone(0, 900, 900, battery=0.01)}
    assert gate.check(FlightCommand(action="return_home", drone_id=0), ds).approved


def test_altitude_limit(gate):
    ds = {0: drone(0, 10, 10)}
    v = gate.check(FlightCommand(action="goto", drone_id=0, waypoints=[(20, 20)], altitude=300), ds)
    assert not v.approved


def test_every_decision_is_logged(gate):
    ds = {0: drone(0, 10, 10)}
    gate.check(FlightCommand(action="hover", drone_id=0, hover_seconds=10), ds)
    gate.check(FlightCommand(action="hover", drone_id=0, hover_seconds=999), ds)
    assert [v.approved for v in gate.log] == [True, False]
