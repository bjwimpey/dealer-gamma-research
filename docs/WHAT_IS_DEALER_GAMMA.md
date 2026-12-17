# What I Was Testing: Dealer Gamma in Plain Terms

You know VWAP. This is the other half of the project — the part built around options
positioning rather than price/volume. Here's the whole idea from the ground up.

---

## 1. The two option "greeks" you need

An **option** gives someone the right to buy (call) or sell (put) an underlying — here, ES
(S&P 500) futures — at a set price. Two sensitivities matter:

- **Delta** — how much the option's price moves per $1 move in the underlying. A call's
  delta runs from 0 (far out-of-the-money) to 1 (deep in-the-money). It's the option's
  "effective position size" in the underlying.

- **Gamma** — how fast delta itself changes as the underlying moves. It's the *acceleration*
  of the option's exposure. Gamma is largest for at-the-money, near-expiry options — which
  is exactly why the near-dated weekly and 0-day options matter so much, and why getting them
  out of the raw data was the central engineering problem.

Think of delta as speed and gamma as how hard the accelerator is being pressed.

---

## 2. Why *dealers'* gamma moves the market

Market-maker **dealers** sell options to the public and don't want directional risk, so they
**hedge** by continuously trading the underlying to keep their net delta near zero
("delta-hedging"). The crucial part is *which direction* they're forced to trade as price
moves — and that depends on whether they are **short gamma** or **long gamma**.

**Short gamma (dealers have net sold options) → they amplify moves.**
Walk through it: a dealer sells a call and hedges. When price *rises*, the call's delta
rises, so the dealer's hedge falls short and they must **buy more** underlying — buying into
strength. When price *falls*, they must **sell** — selling into weakness. Their hedging
pushes price further in whichever direction it's already going.

> Short-gamma dealers are an **amplifier**: buy high, sell low, to stay hedged. The result is
> **higher realized volatility and trending** markets.

**Long gamma (dealers have net bought options) → they dampen moves.**
The hedging flips: they **sell into rallies and buy into dips**, leaning against every move.

> Long-gamma dealers are a **shock absorber**: the result is **lower volatility, mean
> reversion, and "pinning"** to big strike levels.

This is a real, mechanical feedback loop — not a behavioral theory. When dealers are short
gamma, there is genuine forced buying into rallies and selling into selloffs happening in the
underlying, because thousands of hedged option positions demand it.

---

## 3. GEX: turning that into one number a day

**Gamma Exposure (GEX)** aggregates the gamma of *every* outstanding option — weighted by
how many contracts are open (open interest) and by the contract size — and signs it by an
assumption about who is long vs short. Summed across all strikes and expiries, it gives a
single **net dealer gamma** number per day:

- **Net GEX positive** → dealers net **long** gamma → expect a *stable, mean-reverting* day.
- **Net GEX negative** → dealers net **short** gamma → expect a *volatile, trending* day.

There's even a **"gamma flip" level** — the spot price at which net GEX crosses zero, i.e.
the price where the market's character is expected to switch from stabilizing to amplifying.

(One honest wrinkle: *which* sign means "dealers long" depends on an assumption about whether
dealers are long calls or short them — so the project tested both sign conventions rather than
assuming one. The code computes GEX with Black-76 option math on the actual settlement
prices and open interest from the exchange feed, lagged one day so the signal for today uses
only yesterday's known positioning — no look-ahead.)

---

## 4. What I actually tested with it

The whole project was a sequence of increasingly strict questions about whether this
GEX/dealer-gamma signal is *useful* and, ultimately, *tradable*:

1. **Can it tell me when to fade vs when to follow?**
   Use the regime as a switch: trade mean-reversion when dealers are long gamma (stabilizing)
   and trade breakouts when they're short gamma (trending).
   → **No.** The regime it labeled "best for fading" was the *worst* for fading.

2. **Does it predict how volatile the day will actually be?**
   Forget trading rules — just ask whether short-gamma days really are more volatile.
   → **Yes, and it reproduced** across two instruments and two independent six-month windows:
   short-gamma days ran **~60% higher realized volatility**, and the effect was stronger on
   ES (the options' own underlying) than on the Nasdaq — exactly as a real ES-gamma effect
   should behave.

3. **So can I *trade* that volatility prediction?**
   The catch: the options market sees the same positioning I do, so the effect may already be
   baked into option prices. The real test is whether gamma predicts realized volatility
   *beyond what implied volatility already forecast*, after also removing the free information
   in "today tends to look like yesterday."
   → **No.** Once you control for the option market's own forecast and for volatility
   persistence, the predictive edge disappears (and flips sign across windows). **The effect
   is already priced in.** A real signal, but not free money.

4. **Is it at least useful for risk?**
   When simulating the classic "sell volatility and collect the premium" trade, the worst
   losses landed on — and the single worst day in every window was — a **short-gamma day**.
   → **Yes.** The signal is useless as a trade but works as a **risk dial**: it flags the days
   when a volatility-selling book is most exposed, telling you when to size down.

---

## 5. The one-paragraph summary

Dealer gamma is a measurable, mechanical force: when market-makers are net short options,
their hedging *amplifies* price moves (more volatility, trending); when net long, it *dampens*
them (calmer, mean-reverting). Aggregated into a daily GEX number, it genuinely predicts how
volatile a day will be — that part is real and reproducible. But because the option market
already knows the same positioning, that prediction is already in the price: it is **not a
tradable edge**, only a **validated risk-management signal** for when markets are most likely
to move. Proving that — rather than assuming it either way — is what the rest of this project's
tooling was built to do.
