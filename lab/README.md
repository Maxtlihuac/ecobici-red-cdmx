# La memoria del reparto · Synthetic replay

**Pregunta.** Si las solicitudes son idénticas, ¿cuánto influye el inventario inicial en el servicio futuro de un origen? La red es ficticia. Se estudia un mecanismo posible. Falta evidencia para atribuírselo a un operador real.

Run `node lab/verify.cjs` from the project root with Node 22+ and no packages. The browser uses the same motor.js. The verifier checks days 7–9 of the illustrated pair, equal requests, move caps, D7 convergence and the aggregate columns in reference.json to an absolute tolerance of 0.000001. It also reproduces the even-start controls for the initial panel.

## Design

- Each morning lasts 120 minutes. Ten origins start with 60 bikes in total. In one run A has 1 and C has 11. In its pair A has 11 and C has 1. All other origins start with 6. A separate control starts all ten with 6.
- Independent Poisson requests have means 12, 5, 12, 5, 8, 8, 6, 6, 4, 4 per origin. Both runs share request times, potential fallback choices, destination, duration and tie-breaking. If empty, a user tries the paired origin with probability 0.5. An A request served by B counts as service at A and a pickup at B.
- Trips last 8–16 minutes. Four destinations have 17 docks each. Arrival probabilities are 40%, 30%, 20% and 10%. Full destinations divert arrivals to a paired dock then to any free dock. The base case restores bikes overnight to their pickup origin. These returns are separate from counted rebalancing moves.
- Days 1–7 retain the initial allocation. Each later morning permits up to six bike transfers towards integer targets obtained by largest remainders. No future requests enter the decision. No trip chains, sparse observations, route costs or calibration to Mexico City are included.

| Rule | Target after day 7 | Seeds |
|---|---|---|
| H | Share of pickups during the previous seven days | 1–500 |
| R25 | 75% pickup share plus 25% share of minutes empty. Reverts to H when none were empty | 1–500 |
| U | Equal shares | 1–500 |
| D1 | Equal on day 8, then H | 501–1000 |
| D7 | Equal on days 8–14, then H | 501–1000 |

D1 and D7 are follow-up experiments, with a different sample. Seven equal mornings fully replace the observation window by construction in this setting. Rounding, memory duration and overnight returns can all affect persistence.

## Outcomes

Days 22–42 only. For each run compute service at A as total fulfilled A requests divided by total A requests. Average the within-seed difference in percentage points (11 minus 1) to obtain brecha. A1 and A11 are mean service percentages. Other network outcomes average both initializations over mornings and seeds. Viajes counts trips, movimientos counts rebalancing moves, desvios counts destination diversions, min_sin_bici averages minutes without bikes across origin pairs, and parejo reports trips from equal starts.

R25 reduces the synthetic A gap but increases moves, diversions and minutes without bikes per origin pair. H averages more trips from equal starts. Comparing deployment costs, identifying historical neglect and estimating unmet demand remain open questions.
