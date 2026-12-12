"""Tests for lofop.core.events."""

import pytest

from lofop.core.events import EventBus
from lofop.core.exceptions import EventError


class TestSubscribeEmit:
    @staticmethod
    def test_basic_delivery_with_payload():
        bus = EventBus()
        seen = []
        bus.subscribe("train.epoch_end", lambda e: seen.append((e.topic, e["epoch"])))
        failures = bus.emit("train.epoch_end", epoch=3)
        assert failures == []
        assert seen == [("train.epoch_end", 3)]

    @staticmethod
    def test_no_subscribers_is_fine():
        assert EventBus().emit("nobody.listens") == []

    @staticmethod
    def test_topic_isolation():
        bus = EventBus()
        seen = []
        bus.subscribe("a", lambda e: seen.append("a"))
        bus.emit("b")
        assert seen == []

    @staticmethod
    def test_priority_order_then_fifo():
        bus = EventBus()
        order = []
        bus.subscribe("t", lambda e: order.append("low"), priority=-1)
        bus.subscribe("t", lambda e: order.append("first"), priority=10)
        bus.subscribe("t", lambda e: order.append("mid1"))
        bus.subscribe("t", lambda e: order.append("mid2"))
        bus.emit("t")
        assert order == ["first", "mid1", "mid2", "low"]

    @staticmethod
    def test_once_unsubscribes_after_delivery():
        bus = EventBus()
        seen = []
        bus.subscribe("t", lambda e: seen.append(1), once=True)
        bus.emit("t")
        bus.emit("t")
        assert seen == [1]
        assert bus.listeners("t") == []

    @staticmethod
    def test_on_decorator():
        bus = EventBus()
        seen = []

        @bus.on("t", priority=5)
        def handler(event):
            seen.append(event.get("x", "default"))

        bus.emit("t")
        assert seen == ["default"]

    @staticmethod
    def test_unsubscribe():
        bus = EventBus()
        seen = []
        sub = bus.subscribe("t", lambda e: seen.append(1))
        assert bus.unsubscribe(sub) is True
        assert bus.unsubscribe(sub) is False
        bus.emit("t")
        assert seen == []

    @staticmethod
    def test_clear():
        bus = EventBus()
        bus.subscribe("a", lambda e: None)
        bus.subscribe("b", lambda e: None)
        bus.clear("a")
        assert bus.listeners("a") == [] and len(bus.listeners("b")) == 1
        bus.clear()
        assert bus.listeners("b") == []


class TestErrorHandling:
    @staticmethod
    def test_failures_isolated_and_reported():
        bus = EventBus()
        seen = []

        def bad(event):
            raise RuntimeError("boom")

        bus.subscribe("t", bad, priority=1)
        bus.subscribe("t", lambda e: seen.append(1))
        failures = bus.emit("t")
        assert seen == [1]
        assert len(failures) == 1
        assert isinstance(failures[0][1], RuntimeError)

    @staticmethod
    def test_raise_errors_collects_all_failures():
        bus = EventBus()

        def bad(event):
            raise RuntimeError("boom")

        bus.subscribe("t", bad)
        bus.subscribe("t", bad)
        with pytest.raises(EventError) as excinfo:
            bus.emit("t", raise_errors=True)
        assert len(excinfo.value.failures) == 2

    @staticmethod
    def test_invalid_subscriptions_rejected():
        bus = EventBus()
        with pytest.raises(EventError):
            bus.subscribe("", lambda e: None)
        with pytest.raises(EventError):
            bus.subscribe("t", 42)
