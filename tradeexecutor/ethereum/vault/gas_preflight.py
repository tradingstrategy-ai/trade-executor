"""Size and check the gas of ordered vault transactions before signing them.

A node refuses a transaction unless the sender holds its gas limit times its
maximum fee, whatever the transaction would actually use. On 5 December 2026
ECO signed an Ethereum nUSDC share approval and the dependent ``requestRedeem``
with a fixed 15,500,000 gas limit each. The approval needed 0.634 ETH of
upfront balance against the 0.177 ETH the hot wallet held, although the two
calls together used 375,098 gas. See
`issue #1749 <https://github.com/tradingstrategy-ai/trade-executor/issues/1749>`__.

The calls of one vault trade often depend on each other: a redemption request
reverts with ``ERC20InsufficientAllowance`` until the share approval has been
mined. ``eth_estimateGas`` estimates one call against the current state, so it
cannot size the request. ``eth_simulateV1`` executes several calls in order on
top of the latest block, and the request then sees the approval.

:py:func:`plan_vault_transaction_gas` performs these steps before any call is
signed or any nonce is allocated:

1. Read the fee caps that will be signed and the gas wallet balance.
2. Simulate the exact outer transactions in order with fixed limits and an
   overridden sender balance, to measure gas use. Node validation is enabled,
   so the chain's real base fee applies.
3. Add headroom to each measurement and refuse if the sum of the limits times
   the signed fee cap exceeds the gas wallet balance.
4. Simulate again with the selected limits and the real balance. Only success
   marks the limits verified; a failure refuses the trade.

Measured limits are used only on chains in :data:`SIMULATED_GAS_LIMIT_CHAIN_IDS`.
Rollups charge for posting transaction data to Ethereum in ways a simulation
of an unsigned call does not reproduce reliably: Arbitrum adds it to gas units,
and an undersized limit is then refused as ``intrinsic gas too low`` (#1748),
while OP Stack chains charge it on top of gas. Other chains, an RPC without
``eth_simulateV1``, and a call that reverts in the measuring simulation keep the
caller's fixed limits. A call can revert there because an earlier trade of the
same batch funds it, so a revert is not treated as a refusal. It can also
revert because of a guard rejection, a paused vault or missing liquidity: the
fixed limits do not establish that the call will succeed, as before this check
existed. The affordability check applies to fixed limits too.

Batch execution prepares every trade before any is signed, so the caller
passes the gas already committed to earlier unsigned trades of the same gas
wallet, and the balance must cover both.

:py:meth:`tradeexecutor.ethereum.vault.vault_routing.VaultRouting.prepare_vault_flow`
is the caller.
"""

import logging
from dataclasses import dataclass, field

from eth_defi.gas import GasPriceSuggestion
from web3 import Web3
from web3.contract.contract import Contract, ContractFunction

from tradeexecutor.ethereum.tx import TransactionBuilder


logger = logging.getLogger(__name__)


#: Fixed gas added to each simulated call.
#:
#: Matches the headroom used for Lagoon treasury transactions in #1748.
VAULT_GAS_HEADROOM = 100_000

#: Proportional gas added to each simulated call, in addition to the fixed headroom.
#:
#: A redemption that pulls liquidity back from markets can use millions of
#: gas, and its use depends on market state that may change before the
#: transaction is mined. A fixed headroom would then be a negligible margin.
VAULT_GAS_HEADROOM_FRACTION = 0.1

#: Sender balance used while measuring gas, so validation does not refuse a
#: call because the fixed measurement limit is unaffordable.
SIMULATION_BALANCE_OVERRIDE = 2**128

#: Chains where simulated gas use sizes vault transactions.
#:
#: Ethereum mainnet charges only for gas units, which ``eth_simulateV1``
#: measures for the exact outer transaction. Add a rollup only with coverage
#: of how it charges for posting data to Ethereum, see the module documentation.
SIMULATED_GAS_LIMIT_CHAIN_IDS = frozenset({1})


class VaultGasPreflightRefused(Exception):
    """A vault trade's transactions cannot be sent with verified, affordable gas limits.

    Either the gas wallet cannot pay their upfront cost, or the calls failed
    when simulated with the selected limits.

    Raised before any of the trade's transactions is signed, so the trade has
    no signed transactions and no nonce has been allocated.
    """

    def __init__(self, message: str, plan: "VaultGasPlan"):
        super().__init__(message)
        #: The plan that was refused, for persisted diagnostics.
        self.plan = plan


class VaultCallSimulationUnavailable(Exception):
    """The RPC could not simulate the calls, for example ``eth_simulateV1`` is unsupported."""


@dataclass(slots=True)
class PlannedVaultCall:
    """One unsigned call of a vault trade, in the order it will be sent."""

    #: Contract wrapper the transaction builder signs against.
    contract: Contract

    #: The call the custody account makes.
    function: ContractFunction

    #: ``vault_approval`` or ``vault_request``, persisted on the signed transaction.
    role: str

    #: Position among the manager's request calls, or ``None`` for a router approval.
    request_ordinal: int | None

    #: Gas limit of the wrapped call used when simulation is unavailable.
    #:
    #: The transaction builder adds its wrapper overhead to this value.
    fallback_gas_limit: int


@dataclass(slots=True)
class SimulatedCall:
    """Outcome of one call in an ordered ``eth_simulateV1`` request."""

    #: Whether the call succeeded.
    success: bool

    #: Gas the call needs, the larger of the used gas and the peak gas before refunds.
    gas_used: int

    #: Revert or validation message from the node, if the call failed.
    error: str | None = None


@dataclass(slots=True)
class VaultGasPlan:
    """Gas limits and fee caps for a vault trade, checked against the gas wallet.

    Persisted as ``trade.other_data["vault_gas_preflight"]`` through :py:meth:`as_dict`.
    """

    #: Fee caps every transaction of the trade will be signed with.
    gas_price_suggestion: GasPriceSuggestion

    #: Full transaction gas limit for each call, in call order.
    gas_limits: list[int]

    #: Whether ordered simulation measured and then verified :py:attr:`gas_limits`.
    #:
    #: ``False`` means the limits are the caller's fixed fallback limits.
    verified: bool

    #: Address that pays for gas.
    gas_wallet: str

    #: Gas wallet balance in wei when the plan was made.
    balance_wei: int

    #: Upfront cost in wei already committed to earlier unsigned trades of this gas wallet.
    committed_wei: int

    #: Maximum fee per gas in wei that will be signed.
    fee_cap_wei: int

    #: Chain the calls are signed for.
    chain_id: int

    #: Gas each call needed in ordered simulation, if measured.
    simulated_gas_used: list[int] | None = None

    #: Why the fixed limits were kept, if they were.
    fallback_reason: str | None = None

    #: Human-readable call labels, in call order.
    call_labels: list[str] = field(default_factory=list)

    @property
    def required_wei(self) -> int:
        """Upfront balance the node requires across all calls of the trade.

        Each transaction is checked against the remaining balance when it is
        sent. Summing the full limits is conservative: it assumes no gas is
        refunded by an earlier call.
        """
        return sum(self.gas_limits) * self.fee_cap_wei

    def is_affordable(self) -> bool:
        """Whether the gas wallet can pay every call after earlier unsigned trades."""
        return self.required_wei + self.committed_wei <= self.balance_wei

    def as_dict(self) -> dict:
        """JSON-serialisable diagnostics for trade state.

        Wei values are strings, because they can exceed the integer range of
        some JSON consumers.
        """
        return {
            "verified": self.verified,
            "chain_id": self.chain_id,
            "gas_wallet": self.gas_wallet,
            "balance_wei": str(self.balance_wei),
            "committed_wei": str(self.committed_wei),
            "fee_cap_wei": str(self.fee_cap_wei),
            "required_wei": str(self.required_wei),
            "gas_limits": list(self.gas_limits),
            "simulated_gas_used": list(self.simulated_gas_used) if self.simulated_gas_used is not None else None,
            "fallback_reason": self.fallback_reason,
            "calls": list(self.call_labels),
        }


def get_fee_cap(suggestion: GasPriceSuggestion) -> int:
    """Return the highest fee per gas a transaction signed with this suggestion can pay.

    :param suggestion:
        EIP-1559 or legacy gas price suggestion.
    :return:
        ``maxFeePerGas`` for EIP-1559 transactions, otherwise the legacy gas price, in wei.
    """
    params = suggestion.get_tx_gas_params()
    if "maxFeePerGas" in params:
        return int(params["maxFeePerGas"])
    return int(params["gasPrice"])


def _to_int(value: int | str) -> int:
    """Convert a JSON-RPC quantity, which may already be decoded, to an integer."""
    if isinstance(value, str):
        return int(value, 16)
    return int(value)


def simulate_ordered_calls(
    web3: Web3,
    calls: list[dict],
    gas_limits: list[int],
    gas_price_suggestion: GasPriceSuggestion,
    balance_override: dict[str, int] | None = None,
) -> list[SimulatedCall]:
    """Execute calls in order with ``eth_simulateV1`` on top of the latest block.

    Each call sees the state changes of the calls before it, so a redemption
    request can be simulated after the approval it depends on. Node validation
    is enabled: the simulated block uses the chain's base fee and the sender
    must be able to pay each call's gas limit times its fee cap, as when the
    signed transaction is submitted.

    :param web3:
        Connection to the chain the calls are sent on.
    :param calls:
        Outer transactions from :py:meth:`tradeexecutor.ethereum.tx.TransactionBuilder.get_simulation_call`.
    :param gas_limits:
        Full transaction gas limit for each call.
    :param gas_price_suggestion:
        Fee caps the transactions will be signed with.
    :param balance_override:
        Sender balances in wei to set before the first call, or ``None`` to use real balances.
    :return:
        Outcome of each call, in order.
    :raise VaultCallSimulationUnavailable:
        The RPC rejected the request, for example because it does not
        implement ``eth_simulateV1`` or validation refused a call.
    """
    assert len(calls) == len(gas_limits), f"Got {len(calls)} calls but {len(gas_limits)} gas limits"
    fee_params = {key: hex(int(value)) for key, value in gas_price_suggestion.get_tx_gas_params().items()}
    block_state_call = {
        "calls": [
            {**call, "gas": hex(gas_limit), **fee_params}
            for call, gas_limit in zip(calls, gas_limits)
        ],
    }
    if balance_override:
        block_state_call["stateOverrides"] = {
            address: {"balance": hex(balance)}
            for address, balance in balance_override.items()
        }

    try:
        blocks = web3.manager.request_blocking(
            "eth_simulateV1",
            [{"blockStateCalls": [block_state_call], "validation": True}, "latest"],
        )
    except Exception as error:
        raise VaultCallSimulationUnavailable(f"eth_simulateV1 failed: {type(error).__name__}: {error}") from error

    try:
        results = blocks[0]["calls"]
        if len(results) != len(calls):
            raise ValueError(f"{len(results)} results for {len(calls)} calls")
        simulated = []
        for result in results:
            gas_used = _to_int(result["gasUsed"])
            if result.get("maxUsedGas") is not None:
                # Gas refunds lower gasUsed below the limit the call needs while running.
                gas_used = max(gas_used, _to_int(result["maxUsedGas"]))
            success = _to_int(result["status"]) == 1
            error = None
            if not success:
                error_data = result.get("error") or {}
                error = str(error_data.get("message") or error_data or "reverted")
            simulated.append(SimulatedCall(success=success, gas_used=gas_used, error=error))
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise VaultCallSimulationUnavailable(f"eth_simulateV1 returned an unexpected response: {type(error).__name__}: {error}") from error
    return simulated


def _describe_call(call: PlannedVaultCall) -> str:
    """Return a short label for logs and diagnostics."""
    return f"{call.role}:{call.function.fn_name}@{call.function.address}"


def _describe_failure(results: list[SimulatedCall], labels: list[str]) -> str:
    """Name the first call that failed in simulation."""
    for label, result in zip(labels, results):
        if not result.success:
            return f"{label} failed in simulation: {result.error}"
    raise AssertionError("No failed call")


def plan_vault_transaction_gas(
    tx_builder: TransactionBuilder,
    calls: list[PlannedVaultCall],
    committed_wei: int = 0,
) -> VaultGasPlan:
    """Choose verified gas limits for a vault trade's calls and check they are affordable.

    Nothing is signed and no nonce is allocated, so a refused trade leaves no
    transaction behind. See the module documentation for the steps.

    :param tx_builder:
        Builder that will sign the calls. It supplies the outer transactions,
        the fee caps and the gas wallet.
    :param calls:
        Unsigned calls in the order they will be sent.
    :param committed_wei:
        Upfront cost of trades already prepared for the same gas wallet and
        not yet signed, which the balance must also cover.
    :return:
        Limits to sign each call with, and the fee caps to sign them with.
    :raise VaultGasPreflightRefused:
        The gas wallet cannot pay the upfront cost of the selected limits at
        the signed fee cap, or the calls failed at the selected limits.
    """
    assert calls, "A vault trade needs at least one call"
    web3 = tx_builder.web3
    suggestion = tx_builder.fetch_gas_price_suggestion()
    fee_cap = get_fee_cap(suggestion)
    gas_wallet = Web3.to_checksum_address(tx_builder.get_gas_wallet_address())
    balance = web3.eth.get_balance(gas_wallet)
    labels = [_describe_call(call) for call in calls]
    overhead = tx_builder.get_wrapped_call_gas_overhead()
    fallback_limits = [call.fallback_gas_limit + overhead for call in calls]

    def create_plan(gas_limits: list[int], verified: bool, simulated_gas_used: list[int] | None, fallback_reason: str | None) -> VaultGasPlan:
        return VaultGasPlan(
            gas_price_suggestion=suggestion,
            gas_limits=gas_limits,
            verified=verified,
            gas_wallet=gas_wallet,
            balance_wei=balance,
            committed_wei=committed_wei,
            fee_cap_wei=fee_cap,
            chain_id=tx_builder.chain_id,
            simulated_gas_used=simulated_gas_used,
            fallback_reason=fallback_reason,
            call_labels=labels,
        )

    def refuse(plan: VaultGasPlan, detail: str) -> VaultGasPreflightRefused:
        message = (
            f"Refused {len(calls)} vault call(s) because {detail}. Gas wallet {gas_wallet} holds "
            f"{Web3.from_wei(balance, 'ether')} native tokens; gas limits {plan.gas_limits} at a fee cap of "
            f"{Web3.from_wei(fee_cap, 'gwei')} gwei need {Web3.from_wei(plan.required_wei, 'ether')} "
            f"upfront, after {Web3.from_wei(committed_wei, 'ether')} committed to earlier unsigned trades. "
            f"Nothing was signed."
        )
        return VaultGasPreflightRefused(message, plan)

    def fall_back(reason: str) -> VaultGasPlan:
        logger.warning("Using fixed gas limits %s for %s: %s", fallback_limits, labels, reason)
        plan = create_plan(fallback_limits, verified=False, simulated_gas_used=None, fallback_reason=reason)
        if not plan.is_affordable():
            raise refuse(plan, f"the gas wallet cannot pay the fixed limits, used because {reason}")
        return plan

    if tx_builder.chain_id not in SIMULATED_GAS_LIMIT_CHAIN_IDS:
        return fall_back(f"simulated gas limits are not used on chain {tx_builder.chain_id}")

    simulation_calls = [tx_builder.get_simulation_call(call.function) for call in calls]
    if any(call is None for call in simulation_calls):
        return fall_back(f"{type(tx_builder).__name__} does not support transaction simulation")

    # 2. Measure gas use in order with the fixed limits and an unlimited balance.
    try:
        measured = simulate_ordered_calls(
            web3,
            simulation_calls,
            fallback_limits,
            suggestion,
            balance_override={gas_wallet: SIMULATION_BALANCE_OVERRIDE},
        )
    except VaultCallSimulationUnavailable as error:
        return fall_back(str(error))

    if not all(result.success for result in measured):
        return fall_back(_describe_failure(measured, labels))

    # 3. Add headroom and check the upfront cost with the signed fee cap.
    gas_used = [result.gas_used for result in measured]
    limits = [
        used + VAULT_GAS_HEADROOM + int(used * VAULT_GAS_HEADROOM_FRACTION)
        for used in gas_used
    ]
    plan = create_plan(limits, verified=False, simulated_gas_used=gas_used, fallback_reason=None)
    if not plan.is_affordable():
        raise refuse(plan, f"the gas wallet cannot pay the limits from ordered simulation, which used {gas_used} gas")

    # 4. Verify the selected limits with the real balance, as the node will check them.
    try:
        verification = simulate_ordered_calls(web3, simulation_calls, limits, suggestion)
    except VaultCallSimulationUnavailable as error:
        raise refuse(plan, f"verification at the selected limits was rejected: {error}") from error

    if not all(result.success for result in verification):
        raise refuse(plan, f"verification at the selected limits failed: {_describe_failure(verification, labels)}")

    plan.verified = True

    logger.info(
        "Verified vault gas limits %s for %s, simulated use %s, upfront %s of %s wei",
        limits,
        labels,
        gas_used,
        plan.required_wei,
        balance,
    )
    return plan
