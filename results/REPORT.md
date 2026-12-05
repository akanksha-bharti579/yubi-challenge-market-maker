# Yubi Market-Making Agent: Evaluation Report

Held-out seeds 1000..1007 (8/scenario), 3000 steps/episode, runtime 20.8s on 16 worker(s). PnL in tick-lots, marked at the hidden true value.

## Invariants

* Crossed-book events: **0**
* Worst |position| of adaptive agent over all runs: **45** (limit 50)
* Cash and position conservation asserted every episode (strict mode).

## Isolated backtests (mean +- 95% CI)

| scenario | strategy | PnL | Sharpe | max DD | mean abs pos | adverse sel./lot | p50/p99 us |
|---|---|---:|---:|---:|---:|---:|---:|
| calm | adaptive | 21,104 +- 737 | 32.13 | 99 | 10.7 | -0.01 | 106/220 |
| calm | avellaneda | 17,481 +- 192 | 35.02 | 46 | 6.0 | -0.02 | 40/72 |
| calm | naive | 14,344 +- 638 | 14.17 | 328 | 25.5 | 0.00 | 29/60 |
| volatile | adaptive | 16,924 +- 984 | 17.50 | 301 | 5.9 | -0.04 | 108/282 |
| volatile | avellaneda | 14,387 +- 738 | 14.47 | 364 | 5.9 | -0.04 | 41/73 |
| volatile | naive | 12,452 +- 2,411 | 4.53 | 2,442 | 22.9 | -0.16 | 30/59 |
| toxic | adaptive | 17,687 +- 804 | 21.64 | 308 | 8.4 | 0.68 | 111/404 |
| toxic | avellaneda | 14,462 +- 708 | 18.95 | 302 | 8.4 | 0.76 | 42/141 |
| toxic | naive | 7,004 +- 1,939 | 3.76 | 1,098 | 29.4 | 1.22 | 31/93 |
| jumps | adaptive | 5,536 +- 3,536 | 2.10 | 3,690 | 7.2 | 0.10 | 108/586 |
| jumps | avellaneda | -383 +- 4,012 | 0.15 | 5,717 | 7.1 | -0.04 | 41/94 |
| jumps | naive | -2,034 +- 7,190 | -0.15 | 9,175 | 26.0 | -0.25 | 31/99 |
| trend | adaptive | 21,929 +- 674 | 32.15 | 158 | 7.1 | -0.01 | 111/830 |
| trend | avellaneda | 16,865 +- 1,190 | 25.52 | 199 | 8.4 | 0.04 | 42/158 |
| trend | naive | 3,696 +- 3,693 | 2.31 | 4,644 | 33.2 | 0.34 | 32/100 |
| spoof | adaptive | 22,481 +- 574 | 33.09 | 106 | 8.9 | -0.04 | 109/362 |
| spoof | avellaneda | 18,103 +- 403 | 33.18 | 59 | 6.1 | -0.02 | 42/189 |
| spoof | naive | 14,854 +- 467 | 14.05 | 420 | 22.1 | -0.06 | 31/74 |
| flash_crash | adaptive | 18,365 +- 576 | 24.82 | 1,747 | 7.3 | 0.40 | 106/277 |
| flash_crash | avellaneda | 13,066 +- 370 | 14.81 | 3,703 | 6.2 | 0.66 | 41/89 |
| flash_crash | naive | 7,610 +- 1,577 | 4.81 | 4,845 | 26.3 | 1.00 | 29/68 |

## Paired tests: adaptive minus baseline (same seeds => same market path)

| scenario | vs | mean dPnL | t | p | win rate |
|---|---|---:|---:|---:|---:|
| calm | avellaneda | 3,623 | 12.76 | <0.001 | 100% |
| calm | naive | 6,760 | 23.40 | <0.001 | 100% |
| volatile | avellaneda | 2,537 | 14.60 | <0.001 | 100% |
| volatile | naive | 4,473 | 6.52 | <0.001 | 100% |
| toxic | avellaneda | 3,225 | 11.31 | <0.001 | 100% |
| toxic | naive | 10,683 | 17.14 | <0.001 | 100% |
| jumps | avellaneda | 5,918 | 16.62 | <0.001 | 100% |
| jumps | naive | 7,569 | 3.11 | 0.017 | 75% |
| trend | avellaneda | 5,065 | 11.52 | <0.001 | 100% |
| trend | naive | 18,233 | 12.91 | <0.001 | 100% |
| spoof | avellaneda | 4,378 | 32.20 | <0.001 | 100% |
| spoof | naive | 7,627 | 39.09 | <0.001 | 100% |
| flash_crash | avellaneda | 5,299 | 25.27 | <0.001 | 100% |
| flash_crash | naive | 10,755 | 15.49 | <0.001 | 100% |
| **pooled** | avellaneda | 4,292 | 23.40 | <0.001 | 100% |
| **pooled** | naive | 9,443 | 13.62 | <0.001 | 96% |

## Tournament (all agents in one book)

| rank | agent | mean PnL | Sharpe | avg rank | wins | max abs pos |
|---:|---|---:|---:|---:|---:|---:|
| 1 | adaptive | -1,857 +- 1,141 | -1.64 | 1.64 | 14/28 | 49 |
| 2 | avellaneda | -3,873 +- 2,685 | -3.64 | 2.46 | 7/28 | 41 |
| 3 | naive | -7,084 +- 3,162 | -2.77 | 3.54 | 2/28 | 50 |
| 4 | penny | -7,392 +- 3,281 | -3.66 | 3.18 | 5/28 | 50 |
| 5 | naive_tight | -9,835 +- 3,808 | -3.87 | 4.18 | 0/28 | 50 |

## Generalisation to unseen price scales

Scenarios calm, toxic, jumps re-expressed with every price parameter x k (seeds 1700..1702, 2000 steps). PnL / k = comparable units.

| scale | adaptive | avellaneda | naive |
|---|---:|---:|---:|
| x0.5 | 6,683 +- 3,508 | 528 +- 2,711 | 4,385 +- 3,041 |
| x3 | 9,646 +- 3,110 | -2,770 +- 4,721 | -3,856 +- 5,198 |
| x10 | 7,141 +- 1,575 | -7,168 +- 5,854 | -7,329 +- 5,907 |

## Engine benchmark

* 200,000 random orders in 1.44s -> **138,587 orders/s** (7.22 us/order, pure Python)
