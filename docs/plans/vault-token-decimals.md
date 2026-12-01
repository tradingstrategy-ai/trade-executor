# Preserve token decimals when translating trading pairs

## Problem

On 30 November 2026, the ECO vault's gas planner and the Anvil deployment
rehearsal both stopped while building the strategy universe on executor v1481.
`translate_trading_pair()` passed a quote token's decimals as the float `6.0`
to `AssetIdentifier`, which requires an integer. The decimal count controls
token amounts in raw units, so the conversion must preserve the count.

## Change

- In `tradeexecutor/strategy/dex_data_translation.py`, normalise
  integer-valued floats for both base and quote token decimals before building
  identifiers. Pass other values to the existing validation. The pinned
  client already maps Pandas `NaN` to `None`, so the synthetic share-token fallback
  still applies at the same point. `AssetIdentifier` continues to convert
  NumPy `int64` values to Python integers.
- Apply the same conversion in `translate_token()`. The universe also uses it
  to resolve a standalone reserve token from pair data. Both affected commands
  reach these translators through `TradingStrategyUniverse.create_from_dataset()`.
  Preserve the asset model's validation, pair selection and vault admission.

## Validation

- Add focused regression coverage through `translate_trading_pair()`. Check
  that `6.0` becomes integer `6` and one USDC still converts to `1_000_000`
  raw units in pair and reserve translation. Cover an integral base-token
  float and a fractional value that must still fail. Supply the float directly
  to the translator because Pandas-to-DEXPair conversion can already coerce it
  in a local fixture.
- Run the vault metadata translation, HyperCore compatibility and CCTP decimal
  tests with the worktree source and pinned dependencies.
- Build the ECO strategy universe with the deployment command's one-off
  execution context and current pair data when dataset access is available.
- The full six-chain fork rehearsal is a separate deployment check against an
  executor image containing the fix.

## Follow-up on 1 December 2026

The translation fix did not cover callers that build `AssetIdentifier` from
pair data directly. The ECO executor on v1486 crashed at startup in the
satellite-chain branch of `create_uniswap_v3_adapter()`, which passes
`DEXPair.quote_token_decimals` straight to the identifier. The normalisation
now lives in `AssetIdentifier.__post_init__`, and the translation helper was
removed ([#1743](https://github.com/tradingstrategy-ai/trade-executor/pull/1743)).
