"""Discord position status lines."""
import datetime
from unittest import mock

from tradeexecutor.state.identifier import TradingPairKind
from tradeexecutor.strategy.output import format_position


def create_position(partial_duration: datetime.timedelta | None) -> mock.Mock:
    """Create an open position with the live ``get_duration()`` contract.

    :param partial_duration:
        Age reported when the caller asks for an open position's partial duration.
    """
    position = mock.Mock()
    position.position_id = 2
    position.pair.kind = TradingPairKind.exchange_account
    position.pair.get_human_description.return_value = "LIGHTER-vol-USDC"
    position.get_value.return_value = 196.37
    position.get_total_profit_percent.return_value = -0.0175
    position.get_total_profit_usd.return_value = -3.495
    position.is_open.return_value = True
    position.is_frozen.return_value = False
    position.get_duration.side_effect = lambda partial=False: partial_duration if partial else None
    return position


def test_format_position_allocation_is_percent_of_portfolio():
    """Allocation is printed in percent, not as a raw fraction.

    1. Format a 196.37 USD position in a 3,014.83 USD portfolio.
    2. Verify the status line shows 6.51%, rather than 0.07%.
    """
    # 1. The values of the LIX status message of 6 November 2026.
    lines = format_position(create_position(datetime.timedelta(hours=1)), total_equity=3014.83)

    # 2. Check the first status line.
    assert "6.51% of portfolio" in lines[0]


def test_format_position_shows_age_of_open_position():
    """An open position reports its age as plain text.

    1. Format an open position with a sub-second age component.
    2. Verify the age has no tuple punctuation or microseconds.
    """
    # 1. Open positions have an age only when asked for a partial duration.
    age = datetime.timedelta(hours=14, minutes=8, microseconds=34_274)
    lines = format_position(create_position(age), total_equity=3014.83)

    # 2. Check the second status line.
    assert lines[1].endswith("USD), age: 14:08:00")


def test_format_position_labels_new_position():
    """A position with no age yet is still labelled as just opened.

    1. Format a position opened at this instant.
    2. Verify the label.
    """
    # 1. A zero timedelta is falsy.
    lines = format_position(create_position(datetime.timedelta(0)), total_equity=3014.83)

    # 2. Check the second status line.
    assert lines[1].endswith("USD), just opened")
